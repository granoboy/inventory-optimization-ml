"""Development-only CV: diagnose and calibrate an empirical demand distribution."""
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .curve_training_data import CURVE_KEYS, HISTORY_FEATURES, MODEL_FEATURES, SERVICE_CAP
from .curve_model_experiment import (
    SEED, BOOTSTRAP_DRAWS, stable_seed, simulated_service, poisson_service,
    score_predictions, fit_catboost, predict_catboost, model_inputs,
    monotonicity_violations,
)

CONTEXT = HISTORY_FEATURES + ["xyz"]
METHODS = ["poisson", "empirical_bootstrap", "catboost", "global_scale",
           "ml_scale", "hybrid_catboost", "oracle_mean"]


def simulate_demand(history, coefficients, seed, draws=BOOTSTRAP_DRAWS):
    x = np.asarray(history, dtype=float)
    c = np.asarray(coefficients, dtype=float)
    if (not len(x) or not np.isfinite(x).all() or (x < 0).any() or x.mean() <= 0
            or not len(c) or not np.isfinite(c).all() or (c < 0).any() or c.sum() <= 0):
        raise ValueError("Invalid bootstrap inputs")
    rng = np.random.default_rng(seed)
    result = np.zeros(draws)
    for coefficient in c:
        if coefficient > 0:
            result += coefficient * rng.choice(x, size=draws, replace=True)
    if result.mean() <= 0:
        raise ValueError("Zero simulated demand")
    return result


def scaled_service(demand, stock, target_mean):
    """Rescale empirical demand to a supplied mean, preserving relative shape."""
    d = np.asarray(demand, dtype=float)
    if not np.isfinite(target_mean) or target_mean <= 0 or d.mean() <= 0:
        raise ValueError("Expected demand must be positive")
    return simulated_service(d * (target_mean / d.mean()), stock)


def development_rows(frame, split):
    if split.sku.duplicated().any() or not set(split.partition).issubset({"train", "test"}):
        raise ValueError("Invalid frozen split")
    if set(frame.sku) != set(split.sku):
        raise ValueError("Frozen split does not match curve data")
    result = frame[frame.sku.isin(split.loc[split.partition == "train", "sku"])].copy()
    if result.empty or result.sku.nunique() != (split.partition == "train").sum():
        raise ValueError("Missing development curves")
    return result.reset_index(drop=True)


def make_distributions(frame, history, profiles):
    history = history.sort_values("series_index")
    hist = {k: g.normalized_sales.dropna().to_numpy(float)
            for k, g in history.groupby(["sku", "warehouse_id"])}
    prof = {k: dict(zip(g.week_number, g.effective_coefficient))
            for k, g in profiles.groupby(["sku", "warehouse_id"])}
    result = {}
    for keys, g in frame.groupby(CURVE_KEYS, sort=True):
        sku, wh, start, end = keys
        dates = pd.date_range(start, end)
        c = [prof[(sku, wh)][d.isocalendar().week] for d in dates]
        x = hist[(sku, wh)]
        if len(c) != g.horizon_days.iloc[0] or not np.allclose(
                x.mean() * sum(c), g.expected_horizon_demand, rtol=1e-7, atol=1e-9):
            raise ValueError("History/profile does not match features")
        result[keys] = simulate_demand(x, c, stable_seed(keys))
    return result


def curve_metadata(frame, distributions, fn):
    meta = frame[CURVE_KEYS + CONTEXT].drop_duplicates()
    if meta.duplicated(CURVE_KEYS).any():
        raise ValueError("Inconsistent context features")
    meta = meta.merge(fn[CURVE_KEYS + ["fn_expected_demand", "fn_demand_std"]],
                      on=CURVE_KEYS, how="left", validate="one_to_one")
    if (not np.isfinite(meta.fn_expected_demand).all() or (meta.fn_expected_demand <= 0).any()
            or not np.isfinite(meta.fn_demand_std).all() or (meta.fn_demand_std < 0).any()):
        raise ValueError("Invalid or missing FN distribution moments")
    meta["log_mean_ratio"] = np.log(meta.fn_expected_demand / meta.expected_horizon_demand)
    meta["mean_ratio"] = np.exp(meta.log_mean_ratio)
    meta["fn_cv"] = meta.fn_demand_std / meta.fn_expected_demand
    meta["bootstrap_cv"] = [distributions[k].std() / distributions[k].mean()
                            for k in meta[CURVE_KEYS].itertuples(index=False, name=None)]
    return meta


def predict_distribution(frame, distributions, means=None):
    pred = pd.Series(index=frame.index, dtype=float)
    for keys, g in frame.groupby(CURVE_KEYS, sort=True):
        d = distributions[keys]
        pred.loc[g.index] = (simulated_service(d, g.target_otz)
                             if means is None else scaled_service(d, g.target_otz, means[keys]))
    if pred.isna().any():
        raise ValueError("Missing distribution predictions")
    return pred.to_numpy()


def fit_scale(train_meta):
    from catboost import CatBoostRegressor
    # One label per curve; bounded extrapolation to training log-ratio range.
    x = train_meta[CONTEXT].copy()
    x["xyz"] = x.xyz.astype(str)
    model = CatBoostRegressor(iterations=150, depth=3, learning_rate=.04,
                              l2_leaf_reg=8, random_seed=SEED, thread_count=4,
                              verbose=False, allow_writing_files=False, loss_function="MAE")
    model.fit(x, train_meta.log_mean_ratio, cat_features=["xyz"])
    return model


def scale_predictions(model, train_meta, val_meta):
    x = val_meta[CONTEXT].copy()
    x["xyz"] = x.xyz.astype(str)
    log_ratio = np.clip(model.predict(x), train_meta.log_mean_ratio.min(),
                       train_meta.log_mean_ratio.max())
    return np.exp(log_ratio)


def fit_hybrid(train):
    from catboost import CatBoostRegressor
    x = model_inputs(train)
    x["bootstrap_us2"] = train.empirical_bootstrap
    # Preserve monotonicity jointly in the stock ratio and statistical estimate.
    model = CatBoostRegressor(iterations=500, depth=5, learning_rate=.05,
                              l2_leaf_reg=5, random_seed=SEED, thread_count=4,
                              verbose=False, allow_writing_files=False,
                              loss_function="RMSE",
                              monotone_constraints={"target_coverage_ratio": 1,
                                                    "bootstrap_us2": 1})
    w = train.sample_weight.to_numpy(float)
    model.fit(x, train.target_us2, cat_features=["xyz"], sample_weight=w / w.mean())
    return model


def predict_hybrid(model, frame):
    x = model_inputs(frame)
    x["bootstrap_us2"] = frame.empirical_bootstrap
    pred = np.clip(model.predict(x), 0, SERVICE_CAP)
    pred[frame.target_otz.to_numpy() == 0] = 0
    return pred


def cv_partitions(meta, folds=5):
    unique = meta[["sku", "xyz"]].drop_duplicates().sort_values("sku").reset_index(drop=True)
    if unique.sku.duplicated().any():
        raise ValueError("Ambiguous XYZ strata")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    for a, b in splitter.split(unique, unique.xyz):
        yield set(unique.iloc[a].sku), set(unique.iloc[b].sku)


def mean_map(meta, values):
    return dict(zip(meta[CURVE_KEYS].itertuples(index=False, name=None), values))


def run_cv(frame, meta, distributions):
    frame = frame.copy()
    frame["poisson"] = poisson_service(frame.expected_horizon_demand, frame.target_otz)
    frame["empirical_bootstrap"] = predict_distribution(frame, distributions)
    # Oracle is diagnostic only: FN mean is unavailable for unseen SKUs.
    frame["oracle_mean"] = predict_distribution(
        frame, distributions, mean_map(meta, meta.fn_expected_demand))
    chunks = []
    for fold, (train_ids, val_ids) in enumerate(cv_partitions(meta), 1):
        tr = frame[frame.sku.isin(train_ids)].copy()
        va = frame[frame.sku.isin(val_ids)].copy()
        tm = meta[meta.sku.isin(train_ids)].copy()
        vm = meta[meta.sku.isin(val_ids)].copy()
        va["fold"] = fold
        va["catboost"] = predict_catboost(fit_catboost(tr), va)
        ratio = float(np.exp(tm.log_mean_ratio.median()))
        va["global_scale"] = predict_distribution(
            va, distributions, mean_map(vm, vm.expected_horizon_demand * ratio))
        ratios = scale_predictions(fit_scale(tm), tm, vm)
        va["ml_scale"] = predict_distribution(
            va, distributions, mean_map(vm, vm.expected_horizon_demand * ratios))
        va["hybrid_catboost"] = predict_hybrid(fit_hybrid(tr), va)
        va["predicted_mean_ratio"] = va.set_index(CURVE_KEYS).index.map(mean_map(vm, ratios))
        chunks.append(va)
        print(f"Fold {fold}: train={len(train_ids)} validation={len(val_ids)}")
    result = pd.concat(chunks).sort_index()
    if not result.index.equals(frame.index):
        raise ValueError("OOF predictions must cover development rows exactly once")
    for method in METHODS:
        if (not result[method].between(0, SERVICE_CAP).all()
                or monotonicity_violations(result, method)
                or (result.loc[result.target_otz == 0, method] != 0).any()):
            raise ValueError(f"Invalid predicted curve: {method}")
    return result


def run():
    import duckdb
    from .data_loader import ROOT, load_config
    started = time.perf_counter()
    config = load_config()
    source = ROOT / "reports/private/curve_model_experiment"
    split = pd.read_csv(source / "sku_split.csv", dtype={"sku": str})
    with duckdb.connect(str(ROOT / config["paths"]["database"]), read_only=True) as con:
        frame = con.execute("SELECT * FROM curve_training_data ORDER BY selection_rank, target_otz").fetchdf()
        frame = development_rows(frame, split)
        con.register("_development_keys", frame[["sku", "warehouse_id"]].drop_duplicates())
        history = con.execute("""
            SELECT h.sku, h.warehouse_id, h.series_index, h.normalized_sales
            FROM seasonality_adjusted_demand_series h
            JOIN _development_keys USING (sku, warehouse_id)
        """).fetchdf()
        profiles = con.execute("""
            SELECT p.sku, p.warehouse_id, w.week_number, w.effective_coefficient
            FROM sku_seasonality_profiles p
            JOIN weekly_seasonality_profiles w USING (profile_id)
            JOIN _development_keys USING (sku, warehouse_id)
        """).fetchdf()
        fn = con.execute("""
            SELECT i.sku, i.warehouse_id, i.forecast_start, i.forecast_end,
                i.fn_expected_demand, i.fn_demand_std
            FROM forecast_curve_imports i
            JOIN _development_keys USING (sku, warehouse_id)
        """).fetchdf()
    exp = config["experiment"]
    if (not pd.to_datetime(frame.forecast_start).eq(pd.Timestamp(exp.get("forecast_start_date") or exp["calculation_date"])).all()
            or not pd.to_datetime(frame.history_end_date).eq(pd.Timestamp(exp["history_end_date"])).all()):
        raise ValueError("Snapshot mismatch")
    distributions = make_distributions(frame, history, profiles)
    meta = curve_metadata(frame, distributions, fn)
    print("=== 1. DEVELOPMENT DIAGNOSTICS ===")
    print("Development SKUs:", frame.sku.nunique(), "Holdout used: 0")
    print(meta[["mean_ratio", "fn_cv", "bootstrap_cv"]].describe(
        percentiles=[.05, .25, .5, .75, .95]).round(4).to_string())
    print("FN mean within ±10% of historical estimate:",
          round(100 * meta.mean_ratio.between(.9, 1.1).mean(), 2))
    print("\n=== 2. FIVE-FOLD GROUPED CV ===")
    oof = run_cv(frame, meta, distributions)
    metrics = score_predictions(oof, METHODS)
    print("\n=== 3. OOF METRICS (ORACLE NOT A DEPLOYABLE MODEL) ===")
    print(metrics.round(4).to_string(index=False))
    active = oof[oof.target_us2.between(70, 99)].copy()
    error_cols = []
    for method in METHODS:
        col = method + "_mae"
        active[col] = (active[method] - active.target_us2).abs()
        error_cols.append(col)
    diag = meta.merge(active.groupby(CURVE_KEYS)[error_cols].mean().reset_index(),
                      on=CURVE_KEYS, validate="one_to_one")
    print("\n=== 4. WORST BOOTSTRAP DEVELOPMENT CURVES ===")
    print(diag.sort_values("empirical_bootstrap_mae", ascending=False).head(10)[
        ["sku", "xyz", "mean_ratio", "fn_cv", "bootstrap_cv",
         "empirical_bootstrap_mae", "oracle_mean_mae", "ml_scale_mae",
         "hybrid_catboost_mae"]].round(4).to_string(index=False))
    out = ROOT / "reports/private/curve_hybrid_experiment"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "oof_metrics.csv", index=False)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    diag.to_csv(out / "curve_diagnostics.csv", index=False)
    print("\nSaved to reports/private/curve_hybrid_experiment/")
    print(f"Total elapsed: {time.perf_counter()-started:.2f} s")


if __name__ == "__main__":
    run()
