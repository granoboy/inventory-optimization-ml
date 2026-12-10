"""Reconstruct exact service labels from exported FN probability distributions."""
import numpy as np
import pandas as pd

CURVE_KEYS = ["sku", "warehouse_id", "forecast_start", "forecast_end"]
HISTORY_FEATURES = [
    "analysis_days", "horizon_days", "expected_horizon_demand", "adi",
    "positive_cv2", "max_sale_share", "late_sales_share",
    "longest_zero_run_share", "shortage_share", "future_coefficient_mean",
    "future_coefficient_cv",
]
MODEL_FEATURES = HISTORY_FEATURES + ["target_coverage_ratio", "xyz"]
CATEGORICAL_FEATURES = ["xyz"]
SERVICE_CAP = 99.99
FORMULA_TOL = 1e-6


def service_from_distribution(quantities, probabilities_pct, targets):
    """Expected satisfied fraction at each stock level; probabilities in %."""
    q = np.asarray(quantities, dtype=float)
    p = np.asarray(probabilities_pct, dtype=float)
    t = np.asarray(targets, dtype=float)
    if (q.ndim != 1 or p.shape != q.shape or not len(q)
            or not np.isfinite(q).all() or not np.isfinite(p).all()
            or not np.isfinite(t).all() or (q < 0).any()
            or (q != np.floor(q)).any() or (np.diff(q) <= 0).any()
            or (p < 0).any() or abs(p.sum() - 100.) > .01
            or (t < 0).any()):
        raise ValueError("Invalid demand distribution or stock levels")
    p = p / p.sum()
    mean = float(np.dot(q, p))
    if mean <= 0:
        raise ValueError("Expected demand must be positive")
    mass = np.r_[0., np.cumsum(p)]
    demand = np.r_[0., np.cumsum(q * p)]
    j = np.searchsorted(q, t, side="right")
    satisfied = demand[j] + t * (1. - mass[j])
    return np.clip(100. * satisfied / mean, 0., SERVICE_CAP)


def reconstruct_curve(group):
    group = group.sort_values("otz")
    q = group.otz.to_numpy(dtype=float)
    p = group.probability_pct.to_numpy(dtype=float)
    u = group.us2.to_numpy(dtype=float)
    measured = service_from_distribution(q, p, q)
    if not np.isfinite(u).all() or np.max(np.abs(measured - u)) > FORMULA_TOL:
        raise ValueError("Reported US2 disagrees with distribution formula")
    grid = np.arange(int(q.max()) + 1, dtype=np.int64)
    us2 = service_from_distribution(q, p, grid)
    saturated = np.flatnonzero(us2 >= SERVICE_CAP - FORMULA_TOL)
    if len(saturated):
        grid = grid[:saturated[0] + 1]
        us2 = us2[:len(grid)]
    return pd.DataFrame({
        "target_otz": grid,
        "target_us2": us2,
        "is_observed_point": np.isin(grid, q),
        "sample_weight": np.full(len(grid), 1. / len(grid)),
    })


def prepare_training_data(curves, features):
    if curves.empty:
        raise ValueError("No imported curves")
    if curves[CURVE_KEYS + ["selection_rank", "history_end_date"]].isna().any().any():
        raise ValueError("Null curve metadata")
    if features[CURVE_KEYS].duplicated().any():
        raise ValueError("Duplicate feature keys")
    meta = curves[CURVE_KEYS + ["selection_rank", "history_end_date"]].drop_duplicates()
    if meta.duplicated(CURVE_KEYS).any() or meta.selection_rank.duplicated().any():
        raise ValueError("Conflicting curve metadata")
    chunks = []
    for keys, group in curves.groupby(CURVE_KEYS, sort=True):
        result = reconstruct_curve(group)
        for name, value in zip(CURVE_KEYS, keys):
            result[name] = value
        result["selection_rank"] = group.selection_rank.iloc[0]
        result["history_end_date"] = group.history_end_date.iloc[0]
        chunks.append(result)
    labels = pd.concat(chunks, ignore_index=True)
    result = labels.merge(features[CURVE_KEYS + HISTORY_FEATURES + ["xyz"]],
                          on=CURVE_KEYS, how="left", validate="many_to_one",
                          indicator=True)
    if (result["_merge"] != "both").any():
        raise ValueError("Curve has no matching historical features")
    result = result.drop(columns="_merge")
    if (not np.isfinite(result[HISTORY_FEATURES].to_numpy(dtype=float)).all()
            or (result.expected_horizon_demand <= 0).any()
            or result.xyz.isna().any()):
        raise ValueError("Invalid historical features")
    result["target_coverage_ratio"] = result.target_otz / result.expected_horizon_demand
    if not np.isfinite(result.target_coverage_ratio).all():
        raise ValueError("Nonfinite stock-to-demand ratio")
    if result.duplicated(CURVE_KEYS + ["target_otz"]).any():
        raise ValueError("Duplicate training point")
    weights = result.groupby(CURVE_KEYS).sample_weight.sum()
    if not np.allclose(weights, 1.):
        raise ValueError("Incorrect curve weights")
    return result.sort_values(["selection_rank", "target_otz"]).reset_index(drop=True)


def run():
    import duckdb
    from .data_loader import ROOT, load_config
    config = load_config()
    with duckdb.connect(str(ROOT / config["paths"]["database"])) as con:
        curves = con.execute("""
            SELECT sku, warehouse_id, selection_rank, history_end_date,
                   forecast_start, forecast_end, otz, probability_pct, us2
            FROM forecast_curves
            ORDER BY selection_rank, otz
        """).fetchdf()
        exp = config["experiment"]
        expected_start = pd.Timestamp(exp.get("forecast_start_date") or exp["calculation_date"])
        expected_history_end = pd.Timestamp(exp["history_end_date"])
        if (not pd.to_datetime(curves.forecast_start).eq(expected_start).all()
                or not pd.to_datetime(curves.history_end_date).eq(expected_history_end).all()):
            raise ValueError("Imported curves do not match experiment dates")
        features = con.execute(
            "SELECT " + ", ".join(CURVE_KEYS + HISTORY_FEATURES + ["xyz"])
            + " FROM sku_curve_features"
        ).fetchdf()
        result = prepare_training_data(curves, features)
        counts = result.groupby("selection_rank").size()
        operating = result.target_us2.between(70., 99.)
        print("=== CURVE TRAINING DATA ===")
        print("Curves:", len(counts))
        print("Original points:", len(curves))
        print("Training points:", len(result))
        print("Observed points retained:", int(result.is_observed_point.sum()))
        print("Reconstructed points:", int((~result.is_observed_point).sum()))
        print("Points per curve min/median/max:", counts.min(), counts.median(), counts.max())
        print("Points with US2 in [70,99]:", int(operating.sum()))
        print("Curves with a point in [70,99]:", result.loc[operating, "selection_rank"].nunique())
        print("Min/max target OTZ:", result.target_otz.min(), result.target_otz.max())
        print("Total sample weight:", round(result.sample_weight.sum(), 8))
        print("Input features:", len(MODEL_FEATURES))
        print("Input feature names:", ", ".join(MODEL_FEATURES))
        con.execute("BEGIN TRANSACTION").fetchall()
        try:
            con.register("_training_frame", result)
            try:
                con.execute("CREATE OR REPLACE TABLE curve_training_data AS SELECT * FROM _training_frame").fetchall()
            finally:
                con.unregister("_training_frame")
            con.execute("COMMIT").fetchall()
        except Exception:
            con.execute("ROLLBACK").fetchall()
            raise
        print("Table saved: curve_training_data")


if __name__ == "__main__":
    run()
