"""Freeze two optional development extensions, excluding untouched control SKUs."""
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from .control_sample import TASK_COLUMNS, clean_filename, select_control

BATCH_SIZE = 100
BATCHES = 2
SEED = 20261209
PLANNED = 200
ACTUAL = 183
CONTROL_SIZE = 130


def select_extension(features, ranked, original, control, batch_size=BATCH_SIZE,
                     batches=BATCHES, seed=SEED):
    """Alternate ranked diversity and population-proportional random sampling."""
    if batch_size < 2 or batch_size % 2 or batches < 1:
        raise ValueError("Expected positive even batch size and positive batch count")
    main = features.loc[features.is_report_candidate].copy()
    if main.sku.isna().any() or main.sku.duplicated().any():
        raise ValueError("Expected one non-null warehouse per candidate SKU")
    if ranked.selection_rank.duplicated().any() or ranked.sku.duplicated().any():
        raise ValueError("Invalid original ranking")
    original, control = set(original), set(control)
    if original & control:
        raise ValueError("Original/control overlap")
    excluded = original | control
    if not excluded <= set(main.sku):
        raise ValueError("Original/control tasks missing from frozen population")
    rank_map = ranked.set_index("sku").selection_rank
    if not set(ranked.sku) <= set(main.sku):
        raise ValueError("Ranking contains noncandidate SKU")
    tasks = []
    half = batch_size // 2
    for batch in range(1, batches+1):
        diversity = ranked.loc[~ranked.sku.isin(excluded)].sort_values("selection_rank").head(half)
        if len(diversity) != half:
            raise ValueError("Insufficient ranked candidates")
        diverse = main.set_index("sku").loc[diversity.sku].reset_index()[TASK_COLUMNS]
        diverse = diverse.assign(selection_strategy="diversity")
        excluded.update(diverse.sku)
        typical, _ = select_control(features, excluded, primary=half, reserve=0, seed=seed+batch)
        typical = typical[TASK_COLUMNS].assign(selection_strategy="population")
        excluded.update(typical.sku)
        # Interleave so an interrupted batch still covers both strategies.
        both = pd.concat([diverse, typical], ignore_index=True)
        order = np.column_stack([np.arange(half), np.arange(half, 2*half)]).ravel()
        both = both.iloc[order].copy()
        both.insert(0, "batch", batch)
        tasks.append(both)
    result = pd.concat(tasks, ignore_index=True)
    result.insert(0, "selection_rank", np.arange(1, len(result)+1))
    result["source_rank"] = result.sku.map(rank_map).astype("Int64")
    for col in ("forecast_start", "forecast_end"):
        result[col] = pd.to_datetime(result[col]).dt.strftime("%Y-%m-%d")
    result["filename"] = [clean_filename(s, n) for s, n in zip(result.sku, result.selection_rank)]
    if (result.sku.duplicated().any() or set(result.sku) & (original | control)
            or len(result) != batch_size*batches):
        raise ValueError("Extension sample invariant failed")
    return result


def validate_snapshot(tasks, features, start, history_end):
    """Verify date and horizon consistency against the original snapshot."""
    if pd.Timestamp(start) <= pd.Timestamp(history_end):
        raise ValueError("Forecast must follow history")
    begin = pd.to_datetime(tasks.forecast_start)
    end = pd.to_datetime(tasks.forecast_end)
    if (not begin.eq(pd.Timestamp(start)).all()
            or not ((end-begin).dt.days+1 == tasks.horizon_days).all()
            or not (tasks.order_period_days+tasks.extra_stock_days == tasks.horizon_days).all()):
        raise ValueError("Invalid forecast horizon")
    actual = features[TASK_COLUMNS].copy()
    for col in ("forecast_start", "forecast_end"):
        actual[col] = pd.to_datetime(actual[col]).dt.strftime("%Y-%m-%d")
    refs = tasks[TASK_COLUMNS].merge(actual, how="left", on=TASK_COLUMNS, indicator=True)
    if not refs._merge.eq("both").all() or len(refs) != len(tasks):
        raise ValueError("Task snapshot differs from frozen features")


def run():
    import duckdb
    from .data_loader import ROOT, load_config
    config = load_config()
    out = ROOT / "reports/private/forecast_extension_tasks.xlsx"
    control_path = ROOT / "reports/private/forecast_control_tasks.xlsx"
    if out.exists():
        raise FileExistsError(f"Frozen extension tasks already exist: {out}")
    control = pd.read_excel(control_path, sheet_name="tasks", dtype={"sku": str})
    if len(control) != CONTROL_SIZE or control.sku.nunique() != CONTROL_SIZE or control.sku.isna().any():
        raise ValueError("Expected all 130 frozen control tasks")
    if control.role.value_counts().to_dict() != {"primary": 100, "reserve": 30}:
        raise ValueError("Invalid control roles")
    with duckdb.connect(str(ROOT / config["paths"]["database"]), read_only=True) as con:
        features = con.execute("SELECT * FROM sku_curve_features").fetchdf()
        ranked = con.execute("SELECT selection_rank, sku FROM sku_selection_ranked ORDER BY selection_rank").fetchdf()
        train = con.execute("SELECT DISTINCT sku, history_end_date, forecast_start FROM curve_training_data").fetchdf()
    original = ranked.loc[ranked.selection_rank <= PLANNED, "sku"]
    if (len(original) != PLANNED or original.nunique() != PLANNED
            or len(train) != ACTUAL or train.sku.nunique() != ACTUAL
            or not set(train.sku) <= set(original)):
        raise ValueError("Expected original 183 training SKUs within planned 200")
    exp = config["experiment"]
    start = pd.Timestamp(exp.get("forecast_start_date") or exp["calculation_date"])
    end = pd.Timestamp(exp["history_end_date"])
    if (not pd.to_datetime(train.forecast_start).eq(start).all()
            or not pd.to_datetime(train.history_end_date).eq(end).all()):
        raise ValueError("Training snapshot mismatch")
    # Check the control task metadata, not its reports.
    validate_snapshot(control, features, start, end)
    tasks = select_extension(features, ranked, original, control.sku)
    validate_snapshot(tasks, features, start, end)
    summary = tasks.groupby(["batch", "selection_strategy", "xyz"]).size().rename("count").reset_index()
    protocol = pd.DataFrame({"parameter": ["history_end_date", "forecast_start_date", "seed",
        "original_attempts_excluded", "control_tasks_excluded", "batch_size", "batches"],
        "value": [str(end.date()), str(start.date()), SEED, PLANNED, CONTROL_SIZE, BATCH_SIZE, BATCHES]})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".xlsx", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with pd.ExcelWriter(temp_path, engine="openpyxl") as writer:
            tasks.to_excel(writer, sheet_name="tasks", index=False)
            summary.to_excel(writer, sheet_name="strata", index=False)
            protocol.to_excel(writer, sheet_name="protocol", index=False)
            for ws in writer.book.worksheets:
                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions
                for col in ws.columns:
                    ws.column_dimensions[col[0].column_letter].width = min(65, max(12, max(len(str(c.value or "")) for c in col)+2))
        os.link(temp_path, out)
    finally:
        temp_path.unlink(missing_ok=True)
    (out.parent / "forecast_reports_extension_march").mkdir(exist_ok=True)
    print("=== DEVELOPMENT EXTENSION (FROZEN) ===")
    print(summary.to_string(index=False))
    print("Batch sizes:", tasks.groupby("batch").size().to_dict())
    print("Overlap with original:", len(set(tasks.sku) & set(original)))
    print("Overlap with control:", len(set(tasks.sku) & set(control.sku)))
    print("Frozen task list:", out)
    print("Reports directory: reports/private/forecast_reports_extension_march/")
    print("Process batch 1 only; batch 2 remains optional.")


if __name__ == "__main__":
    run()
