"""Load configured US2 separately from frozen history, and assemble correction inputs."""
import argparse
import hashlib
import math
import time

import duckdb
import pandas as pd
from openpyxl import load_workbook

from .data_loader import ROOT, load_config, PARAMETER_COLUMNS
from .independent_stock_assessment import METHODS

SERVICE_HEADER = "Уровень сервиса I рода"
SERVICE_UNITS = ("auto", "fraction", "percentage_points")
KEYS = ["sku", "warehouse_name"]
NUMERIC_FIELDS = {
    "actual_period_days", "min_sales_days", "extra_stock_days",
    "analysis_months", "shortage_threshold_pct", "outlier_filter_pct",
}
MODEL_FIELDS = [
    "include_child_sales", "actual_period_days", "min_sales_days",
    "extra_stock_days", "order_schedule", "weekly_seasonality",
    "analysis_months", "shortage_threshold_pct", "outlier_filter_pct",
    "restore_demand", "liquidity_group",
]


def parse_service(value, number_format="", units="auto"):
    """Return percentage points. Explicit units apply only to unformatted values."""
    if units not in SERVICE_UNITS:
        raise ValueError(f"Unknown service units: {units}")
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None, "missing_service"
    if isinstance(value, bool):
        return None, "invalid_service"
    explicit = False
    if isinstance(value, str):
        value = value.strip().replace("\u00a0", "").replace(" ", "")
        explicit = value.endswith("%")
        if explicit:
            value = value[:-1]
        value = value.replace(",", ".")
    try:
        x = float(value)
    except (ValueError, TypeError):
        return None, "invalid_service"
    if not math.isfinite(x):
        return None, "invalid_service"
    if not explicit and "%" in (number_format or "") and not isinstance(value, str):
        x *= 100.0
    elif not explicit and units == "fraction":
        if not 0 <= x <= 1:
            return None, "invalid_service_units"
        x *= 100.0
    elif not explicit and units == "auto" and 0 < x <= 1:
        return None, "ambiguous_service_units"
    if not 0 <= x <= 100:
        return None, "invalid_service"
    return x, "ready"


def read_service_workbook(path, units="auto"):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if "Sheet1" not in workbook.sheetnames:
            raise ValueError("Missing Sheet1")
        ws = workbook["Sheet1"]
        rows = ws.iter_rows()
        headers = [c.value for c in next(rows)]
        required = {SERVICE_HEADER} | {k for k, v in PARAMETER_COLUMNS.items()
                                      if v in KEYS + MODEL_FIELDS}
        if not required <= set(headers):
            raise ValueError(f"Missing columns: {sorted(required-set(headers))}")
        if any(headers.count(h) != 1 for h in required):
            raise ValueError("Duplicate required column")
        index = {name: headers.index(name) for name in required}
        records = []
        for row in rows:
            if all(c.value is None for c in row):
                continue
            r = {PARAMETER_COLUMNS[k]: row[i].value for k, i in index.items()
                 if k != SERVICE_HEADER}
            cell = row[index[SERVICE_HEADER]]
            r["current_us2"], r["service_status"] = parse_service(
                cell.value, cell.number_format, units)
            records.append(r)
        if not records:
            raise ValueError("Empty parameter workbook")
        return pd.DataFrame(records)
    finally:
        workbook.close()


def clean_key(value):
    return None if value is None or pd.isna(value) or str(value).strip() == "" else str(value)


def equal_setting(field, a, b):
    if pd.isna(a) or pd.isna(b):
        return bool(pd.isna(a) and pd.isna(b))
    if field in NUMERIC_FIELDS:
        try:
            return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9)
        except (ValueError, TypeError):
            return False
    return str(a).strip() == str(b).strip()


def match_working_parameters(baseline, fresh):
    """Match exact SKU/warehouse keys, block changed settings row by row."""
    baseline = baseline.copy()
    fresh = fresh.copy()
    for col in KEYS:
        baseline[col] = baseline[col].map(clean_key)
        fresh[col] = fresh[col].map(clean_key)
    if baseline[KEYS].isna().any().any() or baseline.duplicated(KEYS).any():
        raise ValueError("Invalid working baseline keys")
    fresh = fresh.dropna(subset=KEYS)
    if fresh.duplicated(KEYS).any():
        raise ValueError("Duplicate SKU/warehouse in parameter export")
    lookup = {tuple(r[k] for k in KEYS): r
              for r in fresh.to_dict("records")}
    rows = []
    for r in baseline.to_dict("records"):
        key = tuple(r[k] for k in KEYS)
        f = lookup.get(key)
        out = {k: r[k] for k in KEYS+["warehouse_id"]}
        out.update(current_us2=None, parameter_status="missing_parameter",
                   changed_fields="")
        if f is not None:
            changed = [field for field in MODEL_FIELDS
                       if not equal_setting(field, r[field], f[field])]
            out["current_us2"] = f["current_us2"]
            out["changed_fields"] = ",".join(changed)
            out["parameter_status"] = "snapshot_mismatch" if changed else f["service_status"]
        rows.append(out)
    result = pd.DataFrame(rows)
    result["current_us2"] = pd.to_numeric(result["current_us2"], errors="coerce")
    return result


def create_inputs(con, match, method, end):
    if method not in METHODS:
        raise ValueError(f"Unknown target method: {method}")
    # Requiring one row per working key prevents accidental multiplication.
    for table in ("sku_independent_targets", "sku_independent_effectiveness", "sku_curve_features"):
        if con.execute(f"""SELECT COUNT(*) FROM (
            SELECT sku,warehouse_id FROM {table}
            GROUP BY ALL HAVING COUNT(*)<>1)""").fetchall()[0][0]:
            raise ValueError(f"Duplicate keys: {table}")
    con.register("_matched_parameters", match)
    try:
        con.execute("""
            CREATE OR REPLACE TABLE sku_current_service AS
            SELECT * FROM _matched_parameters
        """).fetchall()
        con.execute(f"""
            CREATE OR REPLACE TABLE sku_correction_inputs AS
            SELECT w.sku,w.warehouse_id,w.warehouse_name,w.xyz,
                w.horizon_days,w.order_period_days,w.extra_stock_days,
                CAST(? AS DATE) AS history_end,
                '{method}' AS target_method,
                p.current_us2,p.parameter_status,p.changed_fields,
                t.target_status,t.target_lookback_days,t.usable_windows,
                t.target_{method} AS target_otz,
                e.feedback_status,e.estimated_actual_us2,e.estimated_lost_sales,
                e.observed_sales,e.shortage_days,e.feedback_days,
                e.min_free_stock,e.mean_free_stock,e.current_free_stock,
                e.above_{method}_pct AS above_target_pct,
                f.report_status,f.is_report_candidate,
                CASE
                    WHEN p.parameter_status IS DISTINCT FROM 'ready'
                        THEN COALESCE(p.parameter_status,'missing_parameter')
                    WHEN t.origin IS DISTINCT FROM CAST(? AS DATE)
                        OR t.h IS DISTINCT FROM w.horizon_days
                        OR e.history_end IS DISTINCT FROM CAST(? AS DATE)
                        THEN 'assessment_snapshot_mismatch'
                    WHEN t.target_status IS DISTINCT FROM 'ready'
                        THEN COALESCE(t.target_status,'missing_target')
                    WHEN e.feedback_status IS DISTINCT FROM 'ready'
                        THEN COALESCE(e.feedback_status,'missing_feedback')
                    WHEN f.is_report_candidate IS DISTINCT FROM TRUE
                        THEN 'outside_main_model_pool'
                    ELSE 'ready_for_prediction'
                END AS input_status
            FROM working_sku w
            LEFT JOIN sku_current_service p USING (sku,warehouse_id)
            LEFT JOIN sku_independent_targets t USING (sku,warehouse_id)
            LEFT JOIN sku_independent_effectiveness e USING (sku,warehouse_id)
            LEFT JOIN sku_curve_features f USING (sku,warehouse_id)
        """, [end,end,end]).fetchall()
        n, distinct = con.execute("""SELECT COUNT(*),COUNT(DISTINCT(sku,warehouse_id))
            FROM sku_correction_inputs""").fetchall()[0]
        if n != distinct or n != len(match):
            raise ValueError("Correction input coverage mismatch")
    finally:
        con.unregister("_matched_parameters")


def run(service_units=None):
    config = load_config()
    units = service_units or config.get("stock_correction", {}).get("current_service_units", "auto")
    if units not in SERVICE_UNITS:
        raise ValueError(f"Unknown service units: {units}")
    method = config.get("stock_correction", {}).get("target_method", "mean_max")
    if method not in METHODS:
        raise ValueError(f"Unknown target method: {method}")
    end = config["experiment"]["history_end_date"]
    path = ROOT/config["paths"]["sku_parameters"]
    started = time.perf_counter()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    fresh = read_service_workbook(path, units)
    if hashlib.sha256(path.read_bytes()).hexdigest() != before:
        raise ValueError("Parameter workbook changed during import")
    with duckdb.connect(str(ROOT/config["paths"]["database"])) as con:
        cols = ", ".join(KEYS+["warehouse_id"]+MODEL_FIELDS)
        baseline = con.execute(f"SELECT {cols} FROM working_sku").df()
        matched = match_working_parameters(baseline, fresh)
        con.execute("BEGIN")
        try:
            create_inputs(con, matched, method, end)
            print("=== CURRENT CONFIGURED US2 ===")
            print("Workbook rows:",len(fresh),"Working keys:",len(matched))
            print("Workbook SHA-256:",before)
            print("Unformatted service units:",units)
            print(con.execute("""SELECT parameter_status,COUNT(*) AS sku_count,
                MIN(current_us2) AS min_us2,MEDIAN(current_us2) AS median_us2,
                MAX(current_us2) AS max_us2 FROM sku_current_service
                GROUP BY 1 ORDER BY 1""").df().round(4).to_string(index=False))
            print("\n=== CHANGED SETTINGS ===")
            print(con.execute("""SELECT changed_fields,COUNT(*) AS sku_count
                FROM sku_current_service WHERE parameter_status='snapshot_mismatch'
                GROUP BY 1 ORDER BY 2 DESC""").df().to_string(index=False))
            print("\n=== CORRECTION INPUT COVERAGE ===")
            print("Target method:",method)
            print(con.execute("""SELECT input_status,COUNT(*) AS sku_count FROM
                sku_correction_inputs GROUP BY 1 ORDER BY 1""").df().to_string(index=False))
            print("\n=== INDEPENDENT SIGNALS AMONG READY INPUTS ===")
            print(con.execute("""SELECT xyz, COUNT(*) AS sku_count,
                COUNT(*) FILTER(WHERE estimated_actual_us2+1e-9<current_us2) AS actual_below_setting,
                COUNT(*) FILTER(WHERE min_free_stock>target_otz) AS persistent_excess,
                COUNT(*) FILTER(WHERE above_target_pct>=80) AS above_target_80pct,
                MEDIAN(target_otz) AS median_target,MEDIAN(estimated_actual_us2) AS median_actual,
                MEDIAN(current_us2) AS median_setting
                FROM sku_correction_inputs WHERE input_status='ready_for_prediction'
                GROUP BY 1 ORDER BY 1""").df().round(4).to_string(index=False))
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    print(f"Elapsed: {time.perf_counter()-started:.2f} s")
    print("No FN parameters, source tables or frozen models changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-units", choices=SERVICE_UNITS,
                        help="Units for unformatted values; overrides local configuration")
    args = parser.parse_args()
    run(args.service_units)
