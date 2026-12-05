"""Nested, deterministic representative sample for manual FN report collection."""
import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .data_loader import ROOT, load_config
from .sku_features import SELECTION_FEATURES


KEYS = ["sku", "warehouse_id"]
DEFAULT_BUDGETS = (50, 100, 150, 200, 300, 500, 750, 1000)
LOG_FEATURES = {"expected_horizon_demand", "adi", "future_coefficient_mean"}
SHARE_FEATURES = {"max_sale_share", "late_sales_share",
                  "longest_zero_run_share", "shortage_share"}


def scale_features(frame, main_mask):
    """Fit transforms and min/max on main pool only; do not clip reserve."""
    matrix = frame.loc[:, SELECTION_FEATURES].to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(matrix).all():
        raise ValueError("Selection features must be finite.")
    if not main_mask.any():
        raise ValueError("No main report candidates.")
    if (matrix < 0).any():
        raise ValueError("Selection features must be nonnegative.")

    parameters = []
    active = []
    for i, name in enumerate(SELECTION_FEATURES):
        col = matrix[:, i]
        transform = "identity"
        if name in LOG_FEATURES:
            if (col <= 0).any():
                raise ValueError(f"{name} must be positive.")
            matrix[:, i] = np.log(col)
            transform = "log"
        elif name == "positive_cv2":
            matrix[:, i] = np.log1p(col)
            transform = "log1p"
        col = matrix[:, i]
        observed_min = float(col[main_mask].min())
        observed_max = float(col[main_mask].max())
        if name in SHARE_FEATURES:
            if (col < -1e-10).any() or (col > 1 + 1e-10).any():
                raise ValueError(f"{name} must lie in [0,1].")
            lower, upper = 0.0, 1.0
        else:
            lower, upper = observed_min, observed_max
        # A constant feature cannot discriminate among main candidates.
        used = observed_max > observed_min
        parameters.append({
            "feature": name, "transform": transform,
            "lower": lower, "upper": upper,
            "observed_min_transformed": observed_min,
            "observed_max_transformed": observed_max, "used_in_distance": used,
        })
        if used:
            matrix[:, i] = (col - lower) / (upper - lower)
            active.append(i)
    if not active:
        # If all main candidates are identical, there is no discriminatory
        # distance; categorical coverage remains meaningful.
        return np.zeros((len(frame), 1)), pd.DataFrame(parameters)
    return np.ascontiguousarray(matrix[:, active]), pd.DataFrame(parameters)


def _canonical_frame(frame):
    frame = frame.sort_values(KEYS, kind="stable").reset_index(drop=True)
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("SKU-warehouse keys must be non-null and unique.")
    for name in ["xyz", "analysis_days", "horizon_days", "positive_days"]:
        if frame[name].isna().any():
            raise ValueError(f"Missing required grouping field: {name}")
    flags = frame[["is_report_candidate", "is_report_reserve"]]
    if flags.isna().any().any() or not (flags.sum(axis=1) == 1).all():
        raise ValueError("Each feature row must belong to exactly one pool.")
    return frame


def _groups(main):
    """Define observed strata (not the Cartesian product of all parameters)."""
    groups = []
    for horizon, sub in main.groupby("horizon_days", sort=True):
        groups.append((f"horizon:{int(horizon)}", sub.index.to_numpy()))
    for (xyz, days), sub in main.groupby(["xyz", "analysis_days"], sort=True):
        groups.append((f"xyz_analysis:{xyz}:{int(days)}", sub.index.to_numpy()))
    # Rarest observed groups first. Stable names break count ties.
    return sorted(groups, key=lambda item: (len(item[1]), item[0]))


def _squared_distance(matrix, i):
    delta = matrix - matrix[i]
    return np.einsum("ij,ij->i", delta, delta) / matrix.shape[1]


def _metrics(distances, prefix):
    if not len(distances):
        return {f"{prefix}_{name}": None for name in
                ("mean", "p50", "p90", "p95", "p99", "max",
                 "within_010_pct", "within_015_pct", "within_020_pct")}
    d = np.sqrt(np.maximum(distances, 0.0))
    q = np.quantile(d, [0.50, 0.90, 0.95, 0.99])
    return {
        f"{prefix}_mean": float(d.mean()),
        f"{prefix}_p50": float(q[0]),
        f"{prefix}_p90": float(q[1]),
        f"{prefix}_p95": float(q[2]),
        f"{prefix}_p99": float(q[3]),
        f"{prefix}_max": float(d.max()),
        **{f"{prefix}_within_{tag}_pct": float(100 * (d <= radius).mean())
           for tag, radius in [("010", 0.10), ("015", 0.15), ("020", 0.20)]},
    }


def select_representatives(frame, max_size=1000, budgets=DEFAULT_BUDGETS):
    if max_size < 1:
        raise ValueError("max_size must be positive.")
    frame = _canonical_frame(frame)
    mask = frame.is_report_candidate.to_numpy(dtype=bool)
    pool = np.flatnonzero(mask)
    reserve = np.flatnonzero(~mask)
    matrix, scaling = scale_features(frame, mask)
    main = frame.loc[mask]
    max_size = min(max_size, len(pool))
    groups = _groups(main)
    n_horizons = main.horizon_days.nunique()
    n_xyz_analysis = main[["xyz", "analysis_days"]].drop_duplicates().shape[0]
    # Build required representatives before calculating any optional prefix.
    mandatory = []
    marked = np.zeros(len(frame), dtype=bool)

    def seed(i, reason):
        if not marked[i]:
            mandatory.append((int(i), reason))
            marked[i] = True

    # Exact observed extrema of each nonconstant selection feature.
    for name in SELECTION_FEATURES:
        values = frame[name].to_numpy(dtype=float)[pool]
        if values.min() == values.max():
            continue
        seed(pool[np.argmin(values)], f"extreme_min:{name}")
        seed(pool[np.argmax(values)], f"extreme_max:{name}")
    # Group representatives are actual SKUs closest to their group mean.
    for name, ids in groups:
        if not marked[ids].any():
            x = matrix[ids]
            delta = x - x.mean(axis=0)
            seed(ids[np.argmin(np.einsum("ij,ij->i", delta, delta))], name)
    mandatory_count = len(mandatory)
    if mandatory_count > max_size:
        raise ValueError(f"max_size={max_size} smaller than mandatory seed count={mandatory_count}.")

    checkpoints = {int(k) for k in budgets if 0 < k <= max_size}
    checkpoints.update((max_size, max(1, mandatory_count)))
    nearest = np.full(len(frame), np.inf)
    nearest_rank = np.zeros(len(frame), dtype=np.int64)
    chosen = []
    reasons = []
    selected_mask = np.zeros(len(frame), dtype=bool)
    coverage = []

    def snapshot():
        size = len(chosen)
        s = frame.iloc[chosen]
        coverage.append({
            "sample_size": size,
            "mandatory_complete": size >= mandatory_count,
            "horizons_covered": s.horizon_days.nunique(),
            "horizons_total": n_horizons,
            "xyz_analysis_covered": s[["xyz", "analysis_days"]].drop_duplicates().shape[0],
            "xyz_analysis_total": n_xyz_analysis,
            "one_positive_day": int((s.positive_days == 1).sum()),
            "two_positive_days": int((s.positive_days == 2).sum()),
            **_metrics(nearest[pool], "main"),
            **_metrics(nearest[reserve], "reserve"),
        })

    def append(i, reason):
        chosen.append(i)
        reasons.append(reason)
        selected_mask[i] = True
        dist = _squared_distance(matrix, i)
        improved = dist < nearest
        nearest[improved] = dist[improved]
        nearest_rank[improved] = len(chosen)
        if len(chosen) in checkpoints:
            snapshot()

    for i, reason in mandatory:
        append(i, reason)
    # Degenerate pool (no varying or group-stratifying numeric feature):
    # _groups normally supplies at least one representative.
    if not chosen:
        append(int(pool[0]), "initial")
    while len(chosen) < max_size:
        available = pool[~selected_mask[pool]]
        i = int(available[np.argmax(nearest[available])])
        if nearest[i] <= 1e-24:
            # All remaining main feature vectors are already represented.
            if coverage[-1]["sample_size"] != len(chosen):
                snapshot()
            break
        append(i, "farthest_first")

    ranking = frame.iloc[chosen].copy().reset_index(drop=True)
    ranking.insert(0, "selection_rank", np.arange(1, len(chosen) + 1))
    ranking.insert(1, "selection_reason", reasons)
    assignments = frame[KEYS + ["report_status", "is_report_candidate"]].copy()
    assignments["nearest_selection_rank"] = nearest_rank
    assignments["nearest_distance"] = np.sqrt(np.maximum(nearest, 0))
    return ranking, pd.DataFrame(coverage), scaling, assignments


def persist_selection(con, results):
    for name, frame in zip(
        ("sku_selection_ranked", "sku_selection_coverage", "sku_selection_scaling",
         "sku_selection_assignments"), results
    ):
        con.register("_selection_frame", frame)
        try:
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _selection_frame")
        finally:
            con.unregister("_selection_frame")


def export_private(root, results):
    path = Path(root) / "reports" / "private"
    path.mkdir(parents=True, exist_ok=True)
    ranking, coverage, scaling, _ = results
    # All identifying data stay in the existing git-ignored directory.
    cols = ["selection_rank", "selection_reason", "sku", "warehouse_id",
            "xyz", "analysis_days", "horizon_days", "order_period_days",
            "extra_stock_days", "forecast_start", "forecast_end", "positive_days",
            *[n for n in SELECTION_FEATURES if n not in ("analysis_days", "horizon_days")]]
    for filename, data in [
        ("sku_selection_ranked.csv", ranking[cols]),
        ("sku_selection_coverage.csv", coverage),
        ("sku_selection_scaling.csv", scaling),
    ]:
        temp = path / (filename + ".tmp")
        data.to_csv(temp, index=False, encoding="utf-8-sig")
        temp.replace(path / filename)


def run(max_size=1000):
    started = time.perf_counter()
    config = load_config()
    with duckdb.connect(str(ROOT / config["paths"]["database"])) as con:
        frame = con.execute("SELECT * FROM sku_curve_features ORDER BY sku, warehouse_id").fetchdf()
        results = select_representatives(frame, max_size)
        con.execute("BEGIN TRANSACTION")
        try:
            persist_selection(con, results)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        con.execute("CHECKPOINT")
    export_private(ROOT, results)
    ranking, coverage, scaling, assignments = results
    complete = coverage[coverage.mandatory_complete]
    print("=== 1. SAMPLING SUMMARY ===")
    print(f"Main pool: {int(frame.is_report_candidate.sum())}")
    print(f"Reserve pool: {int(frame.is_report_reserve.sum())}")
    print(f"Mandatory representatives: {int((ranking.selection_reason != 'farthest_first').sum())}")
    print(f"Ranked representatives: {len(ranking)}")
    print(f"Active distance dimensions: {int(scaling.used_in_distance.sum())}")
    print("\n=== 2. MAIN POOL COVERAGE ===")
    print(coverage[["sample_size", "mandatory_complete", "main_mean", "main_p95",
                    "main_p99", "main_max", "main_within_010_pct",
                    "main_within_015_pct", "main_within_020_pct"]].round(4).to_string(index=False))
    print("\n=== 3. RESERVE POOL COVERAGE ===")
    print(coverage[["sample_size", "reserve_p95", "reserve_max", "reserve_within_015_pct",
                    "reserve_within_020_pct"]].round(4).to_string(index=False))
    print("\n=== 4. REQUIRED STRATA COVERAGE ===")
    print(coverage[["sample_size", "horizons_covered", "horizons_total",
                    "xyz_analysis_covered", "xyz_analysis_total", "one_positive_day",
                    "two_positive_days"]].to_string(index=False))
    print("\n=== 5. SAMPLING INVARIANTS ===")
    print(f"Duplicate SKU-warehouse keys: {int(ranking.duplicated(KEYS).sum())}")
    print(f"Selected reserve rows: {int(ranking.is_report_reserve.sum())}")
    print(f"Missing assignments: {int((assignments.nearest_selection_rank == 0).sum())}")
    print(f"Required coverage complete: {not complete.empty}")
    print("Ranked CSV and coverage diagnostics written to reports/private/.")
    print(f"Total elapsed: {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-size", type=int, default=1000)
    run(parser.parse_args().max_size)
