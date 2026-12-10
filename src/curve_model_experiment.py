"""Fixed SKU holdout: statistical baselines and monotone CatBoost service model."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.model_selection import train_test_split

from .curve_training_data import CURVE_KEYS, MODEL_FEATURES, CATEGORICAL_FEATURES, SERVICE_CAP

SEED = 42
TEST_FRACTION = .20
BOOTSTRAP_DRAWS = 20000
METHODS = ["poisson", "empirical_bootstrap", "catboost"]


def split_skus(frame):
    """One SKU must never occur in both partitions, even across warehouses."""
    sku = frame[["sku", "xyz"]].drop_duplicates().sort_values("sku").reset_index(drop=True)
    if sku.sku.duplicated().any() or sku.xyz.isna().any():
        raise ValueError("Ambiguous SKU stratum")
    train, test = train_test_split(sku.sku.to_numpy(), test_size=TEST_FRACTION,
                                   random_state=SEED, stratify=sku.xyz)
    return sku.assign(partition=np.where(sku.sku.isin(test), "test", "train"))


def poisson_service(mean, stock):
    """Fill rate for discrete Poisson demand; not the probability of no deficit."""
    mu, q = np.broadcast_arrays(np.asarray(mean, dtype=float), np.asarray(stock, dtype=float))
    if (not np.isfinite(mu).all() or not np.isfinite(q).all() or
            (mu <= 0).any() or (q < 0).any() or (q != np.floor(q)).any()):
        raise ValueError("Invalid Poisson inputs")
    served = mu * poisson.cdf(q - 2, mu) + q * poisson.sf(q - 1, mu)
    return np.clip(100 * served / mu, 0, SERVICE_CAP)


def simulated_service(demand, stock):
    """Expected served fraction from a simulated (possibly fractional) distribution."""
    d = np.sort(np.asarray(demand, dtype=float))
    q = np.asarray(stock, dtype=float)
    if (not len(d) or not np.isfinite(d).all() or (d < 0).any()
            or d.sum() <= 0 or not np.isfinite(q).all() or (q < 0).any()):
        raise ValueError("Invalid simulated demand or target stock")
    prefix = np.r_[0., np.cumsum(d)]
    j = np.searchsorted(d, q, side="right")
    return np.clip(100 * (prefix[j] + q * (len(d) - j)) / prefix[-1], 0, SERVICE_CAP)


def bootstrap_service(history, coefficients, stock, seed, draws=BOOTSTRAP_DRAWS):
    history = np.asarray(history, dtype=float)
    coeff = np.asarray(coefficients, dtype=float)
    if (history.ndim != 1 or not len(history) or coeff.ndim != 1 or not len(coeff)
            or not np.isfinite(history).all() or not np.isfinite(coeff).all()
            or (history < 0).any() or (coeff < 0).any()
            or history.mean() <= 0 or coeff.sum() <= 0 or draws <= 0):
        raise ValueError("Invalid historical or seasonal series")
    rng = np.random.default_rng(seed)
    d = np.zeros(draws, dtype=float)
    # One draw per future day. No real future sales or FN distribution is used.
    for c in coeff:
        if c > 0:
            d += c * rng.choice(history, size=draws, replace=True)
    return simulated_service(d, stock)


def stable_seed(keys):
    return int.from_bytes(hashlib.sha256(repr(tuple(keys)).encode()).digest()[:8], "big") ^ SEED


def empirical_predictions(frame, history, profiles):
    hist = {key: g.normalized_sales.dropna().to_numpy(dtype=float)
            for key, g in history.sort_values("series_index").groupby(["sku", "warehouse_id"])}
    prof = {key: dict(zip(g.week_number, g.effective_coefficient))
            for key, g in profiles.groupby(["sku", "warehouse_id"])}
    pred = pd.Series(index=frame.index, dtype=float)
    for keys, g in frame.groupby(CURVE_KEYS, sort=True):
        sku, wh, start, end = keys
        dates = pd.date_range(start, end, freq="D")
        if len(dates) != g.horizon_days.iloc[0]:
            raise ValueError("Horizon/date mismatch")
        if (sku, wh) not in hist or (sku, wh) not in prof:
            raise ValueError("Missing historical series or seasonal profile")
        values = hist[sku, wh]
        coeff = [prof[sku, wh][d.isocalendar().week] for d in dates]
        if not np.allclose(values.mean() * sum(coeff), g.expected_horizon_demand,
                           rtol=1e-7, atol=1e-9):
            raise ValueError("Historical expected demand inconsistent with features")
        pred.loc[g.index] = bootstrap_service(values, coeff, g.target_otz, stable_seed(keys))
    if pred.isna().any():
        raise ValueError("Missing bootstrap predictions")
    return pred.to_numpy()


def model_inputs(frame):
    x = frame[MODEL_FEATURES].copy()
    if x.xyz.isna().any() or not np.isfinite(x.drop(columns="xyz").to_numpy(dtype=float)).all():
        raise ValueError("Invalid input feature")
    x["xyz"] = x.xyz.astype(str)
    return x


def fit_catboost(train):
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(iterations=500, depth=5, learning_rate=.05,
                              l2_leaf_reg=5, random_seed=SEED, thread_count=4,
                              verbose=False, allow_writing_files=False,
                              loss_function="RMSE",
                              monotone_constraints={"target_coverage_ratio": 1})
    weights = train.sample_weight.to_numpy(dtype=float)
    model.fit(model_inputs(train), train.target_us2,
              cat_features=CATEGORICAL_FEATURES, sample_weight=weights / weights.mean())
    return model


def predict_catboost(model, frame):
    result = np.clip(model.predict(model_inputs(frame)), 0, SERVICE_CAP)
    result[frame.target_otz.to_numpy() == 0] = 0
    return result


def score_predictions(frame, methods=METHODS):
    """Each curve has equal weight within each evaluation range."""
    rows = []
    for subset, data in [("all", frame), ("operating_70_99", frame[frame.target_us2.between(70, 99)]),
                         ("observed_only", frame[frame.is_observed_point])]:
        if data.empty:
            continue
        for method in methods:
            error = (data[method] - data.target_us2).abs()
            if not np.isfinite(error).all():
                raise ValueError("Nonfinite prediction")
            per = data[CURVE_KEYS].assign(
                ae=error, se=error**2, within1=(error <= 1).astype(float),
                within2=(error <= 2).astype(float)
            ).groupby(CURVE_KEYS).mean()
            rows.append(dict(subset=subset, method=method, curves=len(per), points=len(data),
                             mae_pp=per.ae.mean(), rmse_pp=np.sqrt(per.se.mean()),
                             within_1pp_pct=100 * per.within1.mean(),
                             within_2pp_pct=100 * per.within2.mean(),
                             worst_curve_mae_pp=per.ae.max()))
    return pd.DataFrame(rows)


def monotonicity_violations(frame, method):
    ordered = frame.sort_values(CURVE_KEYS + ["target_otz"])
    return int((ordered.groupby(CURVE_KEYS)[method].diff() < -1e-7).sum())


def run():
    import duckdb
    from .data_loader import ROOT, load_config
    started = time.perf_counter()
    config = load_config()
    with duckdb.connect(str(ROOT / config["paths"]["database"]), read_only=True) as con:
        frame = con.execute("SELECT * FROM curve_training_data ORDER BY selection_rank, target_otz").fetchdf()
        history = con.execute("""
            SELECT h.sku, h.warehouse_id, h.series_index, h.normalized_sales
            FROM seasonality_adjusted_demand_series h
            JOIN (SELECT DISTINCT sku, warehouse_id FROM curve_training_data) t
            USING (sku, warehouse_id)
        """).fetchdf()
        profiles = con.execute("""
            SELECT p.sku, p.warehouse_id, w.week_number, w.effective_coefficient
            FROM sku_seasonality_profiles p
            JOIN weekly_seasonality_profiles w USING (profile_id)
            JOIN (SELECT DISTINCT sku, warehouse_id FROM curve_training_data) t
            USING (sku, warehouse_id)
        """).fetchdf()
    exp = config["experiment"]
    expected_start = pd.Timestamp(exp.get("forecast_start_date") or exp["calculation_date"])
    if (frame.empty or not pd.to_datetime(frame.forecast_start).eq(expected_start).all()
            or not pd.to_datetime(frame.history_end_date).eq(pd.Timestamp(exp["history_end_date"])).all()):
        raise ValueError("Training data inconsistent with configured snapshot")
    split = split_skus(frame)
    train = frame[frame.sku.isin(split.loc[split.partition == "train", "sku"])].copy()
    test = frame[frame.sku.isin(split.loc[split.partition == "test", "sku"])].copy()
    print("=== 1. SKU HOLDOUT ===")
    print(pd.crosstab(split.xyz, split.partition, margins=True).to_string())
    print("Train points:", len(train), "Test points:", len(test))
    print("SKU overlap:", len(set(train.sku) & set(test.sku)))
    test["poisson"] = poisson_service(test.expected_horizon_demand, test.target_otz)
    test["empirical_bootstrap"] = empirical_predictions(test, history, profiles)
    model = fit_catboost(train)
    test["catboost"] = predict_catboost(model, test)
    scores = score_predictions(test)
    print("\n=== 2. HOLDOUT METRICS (EQUAL CURVE WEIGHTS) ===")
    print(scores.round(4).to_string(index=False))
    print("\n=== 3. PREDICTION INVARIANTS ===")
    for method in METHODS:
        violations = monotonicity_violations(test, method)
        zero = int((test.loc[test.target_otz == 0, method].abs() > 1e-7).sum())
        invalid = int((~np.isfinite(test[method]) | ~test[method].between(0, SERVICE_CAP)).sum())
        print(f"{method}: monotonicity={violations}, zero_stock={zero}, invalid={invalid}")
        if violations or zero or invalid:
            raise ValueError("Prediction invariant failed")
    output = ROOT / "reports/private/curve_model_experiment"
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "metrics.csv", index=False)
    split.to_csv(output / "sku_split.csv", index=False)
    test.to_csv(output / "test_predictions.csv", index=False)
    model.save_model(str(output / "catboost.cbm"))
    importance = pd.DataFrame({"feature": MODEL_FEATURES, "importance": model.feature_importances_})
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(output / "feature_importance.csv", index=False)
    print("\n=== 4. CATBOOST FEATURE IMPORTANCE ===")
    print(importance.round(4).to_string(index=False))
    (output / "experiment.json").write_text(json.dumps({
        "seed": SEED, "test_fraction": TEST_FRACTION, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "history_end_date": exp["history_end_date"], "forecast_start_date": str(expected_start.date()),
        "features": MODEL_FEATURES, "train_skus": int(train.sku.nunique()),
        "test_skus": int(test.sku.nunique()), "catboost_parameters": model.get_params(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nResults saved to reports/private/curve_model_experiment/")
    print(f"Total elapsed: {time.perf_counter()-started:.2f} s")


if __name__ == "__main__":
    run()
