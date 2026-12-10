"""Five-fold development-only experiment on all 183 original FN curves."""
import time
import pandas as pd

from .curve_training_data import CURVE_KEYS
from .curve_model_experiment import score_predictions
from .curve_hybrid_experiment import METHODS, make_distributions, curve_metadata, run_cv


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
    print("=== 1. DEVELOPMENT DIAGNOSTICS ===")
    print("Development SKUs:", frame.sku.nunique(), "New control used: 0")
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
    out = ROOT / "reports/private/curve_development_experiment"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "oof_metrics.csv", index=False)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    diag.to_csv(out / "curve_diagnostics.csv", index=False)
    print("\nSaved to reports/private/curve_development_experiment/")
    print(f"Total elapsed: {time.perf_counter()-started:.2f} s")


if __name__ == "__main__":
    run()
