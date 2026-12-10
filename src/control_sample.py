"""Freeze a proportional XYZ-stratified random control sample for manual FN reports."""
import re
import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20261208
PRIMARY = 100
RESERVE = 30
PLANNED_TRAIN = 200
ACTUAL_TRAIN = 183
KEYS = ["sku", "warehouse_id"]
TASK_COLUMNS = KEYS + ["xyz", "analysis_days", "horizon_days", "order_period_days",
                       "extra_stock_days", "forecast_start", "forecast_end"]


def proportional_allocation(counts, total):
    counts = pd.Series(counts, dtype=int).sort_index()
    if total < 0 or total > counts.sum() or (counts < 0).any() or counts.sum() == 0:
        raise ValueError("Infeasible allocation")
    target = counts / counts.sum() * total
    result = np.floor(target).astype(int)
    remain = total - int(result.sum())
    priority = (target - result).sort_values(ascending=False, kind="stable")
    for group in priority.index[:remain]:
        result.loc[group] += 1
    if (result > counts).any() or result.sum() != total:
        raise ValueError("Invalid allocation")
    return result


def clean_filename(sku, rank):
    text = re.sub(r'[^\w .-]+', '_', str(sku), flags=re.UNICODE)
    text = re.sub(r'\s+', '_', text).strip(" .")
    if not text:
        raise ValueError("Empty SKU filename")
    return f"{rank:03d}_{text}_MAR.xlsx"


def select_control(features, excluded, primary=PRIMARY, reserve=RESERVE, seed=SEED):
    main = features.loc[features.is_report_candidate, TASK_COLUMNS].copy()
    if main[KEYS + ["xyz"]].isna().any().any() or main.sku.duplicated().any():
        raise ValueError("Expected one eligible warehouse per SKU")
    if not main.xyz.isin(["X", "Y", "Z"]).all():
        raise ValueError("Unexpected XYZ category")
    pool = main.loc[~main.sku.isin(set(excluded))].sort_values(KEYS).reset_index(drop=True)
    counts = pool.groupby("xyz").size()
    p = proportional_allocation(counts, primary)
    r = proportional_allocation(counts - p, reserve)
    rng = np.random.default_rng(seed)
    samples, replacements = [], []
    for group, data in pool.groupby("xyz", sort=True):
        order = rng.permutation(len(data))
        n, m = int(p.loc[group]), int(r.loc[group])
        samples.append(data.iloc[order[:n]].assign(role="primary",
                      stratum_order=np.arange(1, n+1)))
        replacements.append(data.iloc[order[n:n+m]].assign(role="reserve",
                           stratum_order=np.arange(1, m+1)))
    # Randomize primary processing order; reserve order remains fixed within XYZ.
    first = pd.concat(samples, ignore_index=True)
    first = first.iloc[rng.permutation(len(first))]
    tasks = pd.concat([first, *replacements], ignore_index=True)
    tasks.insert(0, "selection_rank", np.arange(1, len(tasks)+1))
    tasks["filename"] = [clean_filename(s, n) for s,n in zip(tasks.sku,tasks.selection_rank)]
    for name in ("forecast_start", "forecast_end"):
        tasks[name] = pd.to_datetime(tasks[name]).dt.strftime("%Y-%m-%d")
    summary = pd.DataFrame({"population": counts, "primary": p, "reserve": r})
    summary["population_pct"] = 100 * summary.population / summary.population.sum()
    if len(tasks) != primary+reserve or tasks.sku.duplicated().any() or set(tasks.sku)&set(excluded):
        raise ValueError("Control sample invariant failed")
    return tasks, summary.reset_index()


def run():
    import duckdb
    from .data_loader import ROOT, load_config
    config = load_config()
    out = ROOT / "reports/private/forecast_control_tasks.xlsx"
    if out.exists():
        raise FileExistsError(f"Frozen control tasks already exist: {out}; use existing list.")
    with duckdb.connect(str(ROOT / config["paths"]["database"]), read_only=True) as con:
        features = con.execute("SELECT * FROM sku_curve_features").fetchdf()
        planned = con.execute("SELECT sku FROM sku_selection_ranked WHERE selection_rank <= ?", [PLANNED_TRAIN]).fetchdf()
        train = con.execute("SELECT DISTINCT sku, history_end_date, forecast_start FROM curve_training_data").fetchdf()
    if len(planned) != PLANNED_TRAIN or planned.sku.nunique() != PLANNED_TRAIN:
        raise ValueError("Original planned training sample has changed")
    if len(train) != ACTUAL_TRAIN or train.sku.nunique() != ACTUAL_TRAIN or not set(train.sku)<=set(planned.sku):
        raise ValueError("Expected original 183 training SKUs within planned 200")
    exp = config["experiment"]
    start = pd.Timestamp(exp.get("forecast_start_date") or exp["calculation_date"])
    history_end = pd.Timestamp(exp["history_end_date"])
    if not pd.to_datetime(train.forecast_start).eq(start).all() or not pd.to_datetime(train.history_end_date).eq(history_end).all():
        raise ValueError("Training snapshot mismatch")
    tasks, summary = select_control(features, set(planned.sku))
    if not pd.to_datetime(tasks.forecast_start).eq(start).all() or not (
        (pd.to_datetime(tasks.forecast_end)-pd.to_datetime(tasks.forecast_start)).dt.days+1
        == tasks.horizon_days).all():
        raise ValueError("Control dates inconsistent with frozen snapshot")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("forecast_control_tasks.tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        tasks.to_excel(writer, sheet_name="tasks", index=False)
        summary.to_excel(writer, sheet_name="strata", index=False)
        pd.DataFrame({"parameter":["seed","history_end_date","forecast_start_date","excluded_training_attempts",
                                    "training_curves","primary","reserve"],
                      "value":[SEED,str(history_end.date()),str(start.date()),PLANNED_TRAIN,
                               ACTUAL_TRAIN,PRIMARY,RESERVE]}).to_excel(writer,sheet_name="protocol",index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(65, max(12, max(len(str(c.value or "")) for c in col)+2))
    # Never overwrite the frozen task list, even in a concurrent invocation.
    try:
        os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    (ROOT / "reports/private/forecast_reports_control_march").mkdir(exist_ok=True)
    print("=== INDEPENDENT CONTROL SAMPLE ===")
    print(summary.round(3).to_string(index=False))
    print("Primary:", PRIMARY, "Reserve:", RESERVE)
    print("Overlap with original 200:", len(set(tasks.sku)&set(planned.sku)))
    print("Frozen task list:", out)
    print("Control reports directory: reports/private/forecast_reports_control_march/")


if __name__ == "__main__":
    run()
