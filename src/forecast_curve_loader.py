"""Validate and import manually exported ForecastNOW demand curves."""
import argparse
import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .curve_training_data import SERVICE_CAP

COLUMNS = {
    "Вероятность, %": "probability_pct",
    "Дефицит, руб. за год": "shortage_cost_year",
    "Дефицит, ед. за год": "shortage_units_year",
    "Наценка": "markup",
    "Объём, ед.": "otz",
    "Оптимальность": "optimality",
    "Потери от скоропорта, руб. за год": "expiry_cost_year",
    "Потери от скоропорта, ед. за год": "expiry_units_year",
    "Стоимость ден. средств, руб. за год": "capital_cost_year",
    "Стоимость хранения, руб. за год": "holding_cost_year",
    "Суммарные потери, руб. за год": "total_cost_year",
    "Уровень сервиса I рода, %": "us1",
    "Уровень сервиса II рода, %": "us2",
    "Цена закупки, руб.": "purchase_price",
    "Штраф за недопоставку, руб. за год": "under_delivery_penalty_year",
}
REQUIRED = {"probability_pct", "otz", "us2"}
TOL = 1e-8
# Absolute tolerance in percentage points, only outside service bounds.
US2_BOUNDARY_TOL = 1e-5


def normalized_name(value):
    return "".join(c for c in value.casefold() if c.isalnum())


def identify_file(path, tasks):
    match = re.fullmatch(r"(\d+)[_\s.-]+(.+)", path.stem)
    if not match:
        raise ValueError("Expected ranked filename: NNN_SKU.xlsx")
    rank = int(match[1])
    if rank not in tasks:
        raise ValueError(f"Rank {rank} not in planned tasks")
    if match[2].upper().endswith("_DEC"):
        raise ValueError("December control report in target batch")
    actual = normalized_name(match[2])
    target = normalized_name(str(tasks[rank]["sku"]))
    if actual != target and not (
        match[2].upper().endswith("_MAR")
        and normalized_name(match[2][:-4]) == target
    ):
        raise ValueError(f"Filename does not match rank {rank} SKU: {tasks[rank]['sku']}")
    return rank


def read_report(path):
    corrections = []
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        if len(book.worksheets) != 1:
            raise ValueError("Expected exactly one worksheet")
        sheet = book.worksheets[0]
        it = sheet.values
        headers = [str(v).strip() if v is not None else "" for v in next(it, ())]
        names = [COLUMNS.get(h) for h in headers]
        known = [v for v in names if v]
        if len(known) != len(set(known)):
            raise ValueError("Duplicate known headers")
        if not REQUIRED.issubset(known):
            raise ValueError(f"Missing columns: {sorted(REQUIRED - set(known))}")
        rows = []
        for line, values in enumerate(it, 2):
            if all(v is None for v in values):
                continue
            row = dict.fromkeys(COLUMNS.values())
            for name, value in zip(names, values):
                if name is None or value is None:
                    continue
                try:
                    if isinstance(value, bool):
                        raise ValueError()
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError()
                except (TypeError, ValueError):
                    raise ValueError(f"Row {line}, {name}: not a finite number") from None
                row[name] = number
            if any(row[k] is None for k in REQUIRED):
                raise ValueError(f"Row {line}: missing required numeric value")
            q, p, u = row["otz"], row["probability_pct"], row["us2"]
            if q < 0 or not q.is_integer():
                raise ValueError(f"Row {line}: OTZ must be a nonnegative integer")
            if not -TOL <= p <= 100 + TOL:
                raise ValueError(f"Row {line}: probability outside [0,100]")
            if not -US2_BOUNDARY_TOL <= u <= SERVICE_CAP + US2_BOUNDARY_TOL:
                raise ValueError(f"Row {line}: US2 outside [0,{SERVICE_CAP}] beyond boundary tolerance")
            row["otz"] = int(q)
            row["probability_pct"] = min(100., max(0., p))
            row["us2"] = min(SERVICE_CAP, max(0., u))
            if row["us2"] != u:
                corrections.append(abs(row["us2"] - u))
            rows.append(row)
    finally:
        book.close()

    if not rows:
        raise ValueError("No curve points")
    frame = pd.DataFrame(rows).sort_values("otz").reset_index(drop=True)
    if frame.otz.duplicated().any():
        raise ValueError("Duplicate OTZ points")
    if (np.diff(frame.us2.to_numpy()) < -TOL).any():
        raise ValueError("US2 decreases with higher OTZ")
    prob = frame.probability_pct.to_numpy() / 100
    prob_total = math.fsum(frame.probability_pct)
    if abs(prob_total - 100) > 0.01:
        raise ValueError(f"Probability sum {prob_total:.8f}% differs from 100%")
    q = frame.otz.to_numpy()
    mean = float(np.dot(q, prob) / prob.sum())
    std = float(np.sqrt(np.dot((q - mean) ** 2, prob) / prob.sum()))
    # No interpolation: absent quantities remain absent.
    stats = {
        "point_count": len(frame),
        "us2_boundary_corrections": len(corrections),
        "max_us2_boundary_correction_pp": max(corrections, default=0.),
        "min_otz": int(q.min()),
        "max_otz": int(q.max()),
        "min_us2": float(frame.us2.min()),
        "max_us2": float(frame.us2.max()),
        "probability_sum_pct": prob_total,
        "fn_expected_demand": mean,
        "fn_demand_std": std,
        "max_otz_gap": int(np.diff(q).max()) if len(q) > 1 else 0,
    }
    return frame, stats


def read_batch(directory, ranking, history_end, forecast_start, missing_ranks):
    """Validate against the entire planned prefix before any database writes."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    ranking = ranking.copy()
    if ranking.empty or ranking.selection_rank.duplicated().any():
        raise ValueError("Empty/duplicate ranks in planned sample")
    if ranking[["sku", "warehouse_id"]].duplicated().any():
        raise ValueError("Duplicate SKU-warehouse in planned sample")
    tasks = {int(row["selection_rank"]): row for row in ranking.to_dict("records")}
    if set(tasks) != set(range(1, len(tasks) + 1)):
        raise ValueError("Expected a complete ranked prefix")
    missing_ranks = set(missing_ranks)
    if not missing_ranks <= set(tasks):
        raise ValueError("Missing-rank list contains unplanned ranks")
    start = pd.Timestamp(forecast_start).date()
    history_end = pd.Timestamp(history_end).date()
    if start <= history_end:
        raise ValueError("Forecast must follow end of history")

    for rank, task in tasks.items():
        begin = pd.Timestamp(task["forecast_start"]).date()
        end = pd.Timestamp(task["forecast_end"]).date()
        if begin != start or (end - begin).days + 1 != int(task["horizon_days"]):
            raise ValueError(f"Stale or invalid horizon at rank {rank}")

    paths = sorted(p for p in directory.iterdir()
                   if p.is_file() and p.suffix.lower() == ".xlsx"
                   and not p.name.startswith("~$"))
    seen, curves, manifest, errors = set(), [], [], []
    for path in paths:
        try:
            rank = identify_file(path, tasks)
            if rank in seen:
                raise ValueError(f"Duplicate rank {rank}")
            if rank in missing_ranks:
                raise ValueError(f"Report present for declared missing rank {rank}")
            seen.add(rank)
            task = tasks[rank]
            frame, stats = read_report(path)
            meta = {
                "selection_rank": rank,
                "sku": str(task["sku"]),
                "warehouse_id": int(task["warehouse_id"]),
                "history_end_date": history_end,
                "forecast_start": start,
                "forecast_end": pd.Timestamp(task["forecast_end"]).date(),
                "horizon_days": int(task["horizon_days"]),
                "source_filename": path.name,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            frame = frame.assign(**meta)
            curves.append(frame)
            manifest.append({**meta, **stats})
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    unexpected_missing = set(tasks) - seen - missing_ranks
    if unexpected_missing:
        errors.append(f"Unexpected missing ranks: {sorted(unexpected_missing)}")
    if errors:
        raise ValueError("Batch validation failed:\n" + "\n".join(errors))
    if not curves:
        raise ValueError("No reports to import")
    points = pd.concat(curves, ignore_index=True)
    for name in set(COLUMNS.values()) - {"otz"}:
        points[name] = points[name].astype("Float64")
    imports = pd.DataFrame(manifest).sort_values("selection_rank").reset_index(drop=True)
    assert len(imports) == len(tasks) - len(missing_ranks)
    return points, imports


def persist(con, points, imports):
    """Both tables are replaced atomically."""
    con.execute("BEGIN TRANSACTION").fetchall()
    try:
        for name, data in (("forecast_curves", points),
                           ("forecast_curve_imports", imports)):
            con.register("_curve_import_frame", data)
            try:
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _curve_import_frame").fetchall()
            finally:
                con.unregister("_curve_import_frame")
        duplicate = con.execute("""
            SELECT COUNT(*) FROM (
                SELECT sku, warehouse_id, forecast_start, forecast_end, otz
                FROM forecast_curves GROUP BY ALL HAVING COUNT(*) > 1
            )
        """).fetchone()[0]
        if duplicate:
            raise ValueError("Duplicate curve point keys")
        con.execute("COMMIT").fetchall()
    except Exception:
        con.execute("ROLLBACK").fetchall()
        raise


def run(directory=None, sample_size=200, missing_ranks=(), check_only=False):
    import duckdb
    from .data_loader import ROOT, load_config

    config = load_config()
    directory = Path(directory) if directory else ROOT / "reports/private/forecast_reports_march"
    experiment = config["experiment"]
    database = ROOT / config["paths"]["database"]
    if not database.is_file():
        raise FileNotFoundError(database)
    with duckdb.connect(str(database), read_only=check_only) as con:
        ranking = con.execute("""
            SELECT selection_rank, sku, warehouse_id, horizon_days,
                forecast_start, forecast_end
            FROM sku_selection_ranked WHERE selection_rank <= ?
            ORDER BY selection_rank
        """, [sample_size]).fetchdf()
        if len(ranking) != sample_size:
            raise ValueError("Planned sample size does not match ranking")
        points, imports = read_batch(
            directory, ranking, experiment["history_end_date"],
            experiment.get("forecast_start_date") or experiment["calculation_date"],
            missing_ranks,
        )
        print("=== FORECAST CURVE VALIDATION ===")
        print("Planned reports:", len(ranking))
        print("Missing ranks:", sorted(missing_ranks))
        print("Validated reports:", len(imports))
        print("Curve points:", len(points))
        print("US2 boundary corrections:", int(imports.us2_boundary_corrections.sum()))
        print("Max US2 boundary correction (pp):", imports.max_us2_boundary_correction_pp.max())
        print("Points per report min/median/max:",
              imports.point_count.min(), imports.point_count.median(), imports.point_count.max())
        print("OTZ min/max:", points.otz.min(), points.otz.max())
        print("US2 min/max:", points.us2.min(), points.us2.max())
        print("Probability sum min/max:",
              imports.probability_sum_pct.min(), imports.probability_sum_pct.max())
        print("Curves with gaps:", int((imports.max_otz_gap > 1).sum()))
        print("Curves with one point:", int((imports.point_count == 1).sum()))
        print("Curves starting above zero:", int((imports.min_otz > 0).sum()))
        print("Curves ending below 99%:", int((imports.max_us2 < 99).sum()))
        print("Identical file hashes:", int(imports.source_sha256.duplicated().sum()))
        print("Forecast start/end:", imports.forecast_start.min(), imports.forecast_end.max())
        if not check_only:
            persist(con, points, imports)
            print("Tables saved: forecast_curves, forecast_curve_imports")
        else:
            print("Validation only. Database unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--missing-ranks", type=int, nargs="*", default=[])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.sample_size, args.missing_ranks, args.check_only)
