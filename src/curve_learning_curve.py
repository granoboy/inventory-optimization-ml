"""Learning curves on original development SKUs; no independent control labels."""
import time
import numpy as np
import pandas as pd
from sklearn.isotonic import isotonic_regression

from .curve_training_data import CURVE_KEYS, SERVICE_CAP
from .curve_model_experiment import (SEED, poisson_service, fit_catboost, predict_catboost,
                                    monotonicity_violations, score_predictions)
from .curve_hybrid_experiment import (make_distributions, curve_metadata, cv_partitions,
    predict_distribution, mean_map, fit_scale, scale_predictions, fit_hybrid, predict_hybrid)

MODELS = ["catboost", "ml_scale", "hybrid_catboost"]
BASELINES = ["poisson", "empirical_bootstrap"]
SIZES = (25, 50, 75, 100)
REPEATS = 3


def nested_order(meta, train_ids, seed):
    """Randomized within XYZ, progressively allocate by proportional deficit."""
    rows = meta.loc[meta.sku.isin(train_ids), ["sku", "xyz"]].drop_duplicates().sort_values("sku")
    if rows.sku.duplicated().any() or set(rows.sku) != set(train_ids) or rows.xyz.isna().any():
        raise ValueError("Invalid training strata")
    rng = np.random.default_rng(seed)
    pools = {str(k): list(rng.permutation(g.sku.to_numpy())) for k, g in rows.groupby("xyz")}
    totals = {k: len(v) for k, v in pools.items()}
    used = dict.fromkeys(pools, 0)
    result = []
    for step in range(1, len(rows)+1):
        k = max((k for k in pools if used[k] < totals[k]),
                key=lambda k: (step*totals[k]/len(rows)-used[k], k))
        result.append(pools[k][used[k]])
        used[k] += 1
    return result


def operating_scores(frame, methods):
    scores = score_predictions(frame, methods)
    result = scores.loc[scores.subset.eq("operating_70_99")].drop(columns="subset").copy()
    if len(result) != len(methods) or not result.curves.eq(frame.sku.nunique()).all():
        raise ValueError("Each SKU must have an operating-range point")
    return result


def fit_predict(tr, va, tm, vm, distributions):
    """Fit fixed previous models, predict both training and validation curves."""
    tr, va = tr.copy(), va.copy()
    direct = fit_catboost(tr)
    scale = fit_scale(tm)
    hybrid = fit_hybrid(tr)
    for data, meta in [(tr, tm), (va, vm)]:
        data["catboost"] = predict_catboost(direct, data)
        ratio = scale_predictions(scale, tm, meta)
        data["ml_scale"] = predict_distribution(
            data, distributions, mean_map(meta, meta.expected_horizon_demand * ratio))
        data["hybrid_catboost"] = predict_hybrid(hybrid, data)

    return tr, va


def enforce_curve_invariants(data, method):
    """Project nonmonotone predictions onto monotone curves; report raw deviations."""
    raw = data[method].to_numpy(dtype=float)
    invalid = ~np.isfinite(raw) | (raw < 0) | (raw > SERVICE_CAP)
    bad_zero = (data.target_otz.to_numpy() == 0) & (raw != 0)
    if invalid.any() or bad_zero.any():
        raise ValueError(f"{method}: invalid={int(invalid.sum())}, zero_stock={int(bad_zero.sum())}")
    if not data.index.is_unique:
        raise ValueError("Nonunique prediction index")
    n_steps, n_curves, max_drop, max_change = 0, 0, 0., 0.
    for _, curve in data.sort_values(CURVE_KEYS + ["target_otz"]).groupby(CURVE_KEYS, sort=False):
        values = curve[method].to_numpy(dtype=float)
        drops = -np.diff(values)
        if not (drops > 0).any():
            continue
        # Least-squares nondecreasing projection without reference FN labels.
        corrected = isotonic_regression(values, y_min=0., y_max=SERVICE_CAP, increasing=True)
        n_steps += int((drops > 0).sum())
        n_curves += 1
        max_drop = max(max_drop, float(drops.max()))
        max_change = max(max_change, float(np.abs(corrected-values).max()))
        data.loc[curve.index, method] = corrected
    if (monotonicity_violations(data, method)
            or not data[method].between(0, SERVICE_CAP).all()
            or (data.loc[data.target_otz == 0, method] != 0).any()):
        raise ValueError(f"Invalid curve after projection: {method}")
    return dict(method=method, raw_reverse_steps=n_steps, corrected_curves=n_curves,
                max_raw_drop_pp=max_drop, max_correction_pp=max_change)



def learning_curve(frame, meta, distributions, sizes=SIZES, repeats=REPEATS):
    if not frame.index.is_unique or meta.sku.duplicated().any() or set(meta.sku) != set(frame.sku):
        raise ValueError("Expected one curve per development SKU and unique row index")
    if repeats < 1 or not sizes or tuple(sorted(set(sizes))) != tuple(sizes) or sizes[0] < 1:
        raise ValueError("Invalid sizes/repeats")
    frame = frame.copy()
    frame["poisson"] = poisson_service(frame.expected_horizon_demand, frame.target_otz)
    frame["empirical_bootstrap"] = predict_distribution(frame, distributions)
    baseline = operating_scores(frame, BASELINES)
    folds = list(cv_partitions(meta))
    if sizes[-1] >= min(len(tr) for tr, _ in folds):
        raise ValueError("Partial sizes must be smaller than the full training fold")
    scenarios = [(str(s), s, r) for s in sizes for r in range(1, repeats+1)]
    scenarios += [("full", None, 1)]
    fold_results, repeat_results, assignments = [], [], []
    for size, n, rep in scenarios:
        chunks, train_metrics, actual_sizes = [], [], []
        for fold, (train_ids, val_ids) in enumerate(folds, 1):
            if n is not None:
                order = nested_order(meta, train_ids, SEED+1000*rep+fold)
                train_ids = set(order[:n])
            if train_ids & val_ids:
                raise ValueError("SKU leakage")
            tr = frame.loc[frame.sku.isin(train_ids)].copy()
            va = frame.loc[frame.sku.isin(val_ids)].copy()
            tm = meta.loc[meta.sku.isin(train_ids)].copy()
            vm = meta.loc[meta.sku.isin(val_ids)].copy()
            try:
                train_pred, val_pred = fit_predict(tr, va, tm, vm, distributions)
                diagnostics = {}
                for partition, predictions in [("train", train_pred), ("validation", val_pred)]:
                    diag = pd.DataFrame([enforce_curve_invariants(predictions, m) for m in MODELS])
                    diagnostics[partition] = diag.rename(columns={c: f"{partition}_{c}"
                        for c in diag.columns if c != "method"})
            except ValueError as exc:
                raise ValueError(f"size={size}, repeat={rep}, fold={fold}: {exc}") from exc
            train_score = operating_scores(train_pred, MODELS)
            val_score = operating_scores(val_pred, MODELS)
            fold_score = val_score.merge(train_score[["method", "mae_pp"]].rename(
                columns={"mae_pp": "train_mae_pp"}), on="method", validate="one_to_one")
            fold_score = fold_score.assign(size=size, repeat=rep, fold=fold, train_skus=len(train_ids))
            for diag in diagnostics.values():
                fold_score = fold_score.merge(diag, on="method", validate="one_to_one")
            fold_results.append(fold_score)
            train_metrics.append(train_score.assign(train_skus=len(train_ids)))
            chunks.append(val_pred)
            actual_sizes.append(len(train_ids))
            assignments.extend(dict(size=size, repeat=rep, fold=fold, sku=sku, role=role)
                for role, ids in [("train", train_ids), ("validation", val_ids)] for sku in sorted(ids))
        oof = pd.concat(chunks).sort_index()
        if not oof.index.equals(frame.sort_index().index):
            raise ValueError("Validation must cover every development row exactly once per repeat")
        scores = operating_scores(oof, MODELS)
        # Each validation curve has equal weight. Train score averages fold macro MAE,
        # not an independent estimate on unique SKUs.
        train_mean = pd.concat(train_metrics).groupby("method").mae_pp.mean()
        scores["train_mae_pp"] = scores.method.map(train_mean)
        repeat_results.append(scores.assign(size=size, repeat=rep,
            train_min=min(actual_sizes), train_max=max(actual_sizes)))
        print(f"Size {size}, repeat {rep}: completed {len(folds)} folds", flush=True)
    per_repeat = pd.concat(repeat_results, ignore_index=True)
    summary = per_repeat.groupby(["size", "method"], sort=False).agg(
        train_min=("train_min", "min"), train_max=("train_max", "max"),
        repeats=("repeat", "count"), validation_mae_pp=("mae_pp", "mean"),
        repeat_mae_sd=("mae_pp", "std"), train_mae_pp=("train_mae_pp", "mean"),
        validation_rmse_pp=("rmse_pp", "mean"), within_1pp_pct=("within_1pp_pct", "mean"),
        within_2pp_pct=("within_2pp_pct", "mean"), worst_curve_mae_pp=("worst_curve_mae_pp", "mean")
    ).reset_index()
    summary["gap_pp"] = summary.validation_mae_pp - summary.train_mae_pp
    return baseline, summary, per_repeat, pd.concat(fold_results, ignore_index=True), pd.DataFrame(assignments)


def run():
    import duckdb
    from .data_loader import ROOT, load_config
    started = time.perf_counter()
    config = load_config()
    with duckdb.connect(str(ROOT / config["paths"]["database"]), read_only=True) as con:
        frame = con.execute("SELECT * FROM curve_training_data ORDER BY selection_rank, target_otz").fetchdf()
        planned = con.execute("SELECT sku FROM sku_selection_ranked WHERE selection_rank <= 200").fetchdf()
        if (len(planned) != 200 or planned.sku.nunique() != 200
                or frame.sku.nunique() != 183 or not set(frame.sku)<=set(planned.sku)):
            raise ValueError("Expected the original 183 training curves; never import control into training tables")
        frame = frame.reset_index(drop=True)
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
    print("Development SKUs:", frame.sku.nunique(), "Independent control used: 0", flush=True)
    base, summary, repeats, folds, assignments = learning_curve(frame, meta, distributions)
    print("\n=== 1. FIXED STATISTICAL BASELINES (70-99%) ===")
    print(base.round(4).to_string(index=False))
    print("\n=== 2. LEARNING CURVES (70-99%, EQUAL CURVE WEIGHTS) ===")
    print(summary.round(4).to_string(index=False))
    print("\n=== 3. RAW MONOTONICITY DIAGNOSTICS ===")
    for partition in ("train", "validation"):
        cols = {f"{partition}_raw_reverse_steps": "sum",
                f"{partition}_corrected_curves": "sum",
                f"{partition}_max_raw_drop_pp": "max",
                f"{partition}_max_correction_pp": "max"}
        print(partition)
        print(folds.groupby("method").agg(cols).round(8).to_string())
    out = ROOT / "reports/private/curve_learning_curve"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("baselines", base), ("summary", summary), ("repeat_metrics", repeats),
                       ("fold_metrics", folds), ("assignments", assignments)]:
        data.to_csv(out / f"{name}.csv", index=False)
    print("\nSaved to reports/private/curve_learning_curve/")
    print(f"Total elapsed: {time.perf_counter()-started:.2f} s")


if __name__ == "__main__":
    run()
