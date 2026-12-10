"""Weekly seasonal normalization and future-horizon seasonal features."""
import math
import time

import duckdb
import pandas as pd

from .data_loader import ROOT, load_config
from .data_validation import report


def get_settings(config):
    settings = config.get("seasonality", {})
    enabled = settings.get("weekly_enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("weekly_enabled must be boolean.")
    low = float(settings.get("weekly_min_coefficient", 0.2))
    high = float(settings.get("weekly_max_coefficient", 10.0))
    if not (math.isfinite(low) and math.isfinite(high)
            and 0 <= low <= 1 <= high):
        raise ValueError("Seasonality bounds must satisfy 0 <= min <= 1 <= max.")
    return enabled, low, high


def create_seasonality_profiles(con, config):
    enabled, low, high = get_settings(config)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE parsed_weekly_seasonality AS
        SELECT sku, warehouse_id,
            TRY_CAST(string_split(CAST(weekly_seasonality AS VARCHAR), ',')
                AS DOUBLE[]) AS coefficients
        FROM working_sku
    """)
    bad = con.execute("""
        SELECT COUNT(*) FROM parsed_weekly_seasonality
        WHERE coefficients IS NULL
           OR len(coefficients) <> 53
           OR list_count(coefficients) <> 53
    """).fetchone()[0]
    bad_coefficients = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT DISTINCT coefficients FROM parsed_weekly_seasonality
        ) p, UNNEST(p.coefficients) AS u(coefficient)
        WHERE coefficient < 0 OR NOT isfinite(coefficient)
    """).fetchone()[0]
    duplicate_keys = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT sku, warehouse_id FROM parsed_weekly_seasonality
            GROUP BY sku, warehouse_id HAVING COUNT(*) <> 1
        )
    """).fetchone()[0]
    if bad or bad_coefficients or duplicate_keys:
        raise ValueError(
            "Every SKU-warehouse must have exactly one profile of "
            "53 finite, nonnegative weekly coefficients."
        )

    # Hash numeric values, not the original formatting; independent of SKU order.
    con.execute("""
        CREATE OR REPLACE TABLE weekly_seasonality_profiles AS
        WITH profiles AS (
            SELECT DISTINCT coefficients FROM parsed_weekly_seasonality
        )
        SELECT
            SHA256(CAST(coefficients AS VARCHAR)) AS profile_id,
            CAST(week_number AS INTEGER) AS week_number,
            coefficient AS raw_coefficient,
            CASE
                WHEN NOT CAST(? AS BOOLEAN) THEN 1.0
                WHEN coefficient < ? THEN 0.0
                ELSE LEAST(coefficient, ?)
            END AS effective_coefficient
        FROM profiles,
            UNNEST(coefficients) WITH ORDINALITY AS u(coefficient, week_number)
        ORDER BY profile_id, week_number
    """, [enabled, low, high])
    con.execute("""
        CREATE OR REPLACE TABLE sku_seasonality_profiles AS
        SELECT sku, warehouse_id,
            SHA256(CAST(coefficients AS VARCHAR)) AS profile_id
        FROM parsed_weekly_seasonality
    """)
    con.execute("DROP TABLE parsed_weekly_seasonality")


def create_seasonality_adjusted_series(con):
    missing = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT DISTINCT sku, warehouse_id FROM filtered_demand_series
        ) f
        LEFT JOIN sku_seasonality_profiles p USING (sku, warehouse_id)
        WHERE p.profile_id IS NULL
    """).fetchone()[0]
    if missing:
        raise ValueError("Missing weekly seasonality profile for filtered SKU.")

    con.execute("""
        CREATE OR REPLACE TABLE seasonality_adjusted_demand_series AS
        SELECT f.*,
            CAST(WEEK(f.source_date) AS INTEGER) AS iso_week,
            w.raw_coefficient AS raw_seasonality_coefficient,
            w.effective_coefficient AS seasonality_coefficient,
            w.effective_coefficient = 0 AS seasonal_day_excluded,
            CAST(f.filtered_sales AS DOUBLE)
                / NULLIF(w.effective_coefficient, 0) AS normalized_sales
        FROM filtered_demand_series f
        INNER JOIN sku_seasonality_profiles p USING (sku, warehouse_id)
        INNER JOIN weekly_seasonality_profiles w
            ON w.profile_id = p.profile_id
            AND w.week_number = WEEK(f.source_date)
        ORDER BY f.sku, f.warehouse_id, f.series_index
    """)


def create_seasonality_statistics(con, config):
    experiment = config["experiment"]
    calculation_date = pd.Timestamp(experiment["calculation_date"])
    forecast_start = pd.Timestamp(
        experiment.get("forecast_start_date") or experiment["calculation_date"]
    )
    if pd.isna(forecast_start) or forecast_start < calculation_date:
        raise ValueError("Forecast start must not precede calculation date.")
    forecast_start = forecast_start.date().isoformat()

    invalid_horizons = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT DISTINCT sku, warehouse_id
            FROM seasonality_adjusted_demand_series
        ) h
        LEFT JOIN working_sku p USING (sku, warehouse_id)
        WHERE p.horizon_days IS NULL OR p.horizon_days <= 0
            OR p.horizon_days <> FLOOR(p.horizon_days)
    """).fetchone()[0]
    if invalid_horizons:
        raise ValueError("Every filtered SKU must have a positive integer horizon.")

    con.execute(f"""
        CREATE OR REPLACE TABLE sku_seasonality_statistics AS
        WITH historical AS (
            SELECT sku, warehouse_id,
                COUNT(*) AS historical_days,
                COUNT(*) FILTER (WHERE seasonal_day_excluded)
                    AS historical_excluded_days,
                COUNT(normalized_sales) AS normalized_days,
                COUNT(*) FILTER (WHERE normalized_sales > 0)
                    AS normalized_positive_days,
                SUM(filtered_sales) AS filtered_sales_total,
                COALESCE(SUM(filtered_sales) FILTER (WHERE seasonal_day_excluded), 0)
                    AS excluded_sales,
                SUM(normalized_sales) AS normalized_sales_total,
                AVG(normalized_sales) AS normalized_daily_sales,
                AVG(seasonality_coefficient) AS historical_mean_coefficient
            FROM seasonality_adjusted_demand_series
            GROUP BY sku, warehouse_id
        ),
        future_dates AS (
            SELECT h.sku, h.warehouse_id, p.profile_id,
                DATE '{forecast_start}' + CAST(day_offset AS INTEGER) AS date
            FROM historical h
            INNER JOIN working_sku s USING (sku, warehouse_id)
            INNER JOIN sku_seasonality_profiles p USING (sku, warehouse_id)
            CROSS JOIN LATERAL RANGE(CAST(s.horizon_days AS BIGINT)) t(day_offset)
        ),
        future AS (
            SELECT d.sku, d.warehouse_id,
                MIN(d.date) AS forecast_start,
                MAX(d.date) AS forecast_end,
                COUNT(*) AS horizon_days,
                COUNT(*) FILTER (WHERE w.effective_coefficient = 0)
                    AS future_zero_days,
                SUM(w.effective_coefficient) AS future_coefficient_sum,
                AVG(w.effective_coefficient) AS future_coefficient_mean,
                MIN(w.effective_coefficient) AS future_coefficient_min,
                MAX(w.effective_coefficient) AS future_coefficient_max,
                STDDEV_POP(w.effective_coefficient) AS future_coefficient_std
            FROM future_dates d
            INNER JOIN weekly_seasonality_profiles w
                ON w.profile_id = d.profile_id AND w.week_number = WEEK(d.date)
            GROUP BY d.sku, d.warehouse_id
        )
        SELECT h.*, f.* EXCLUDE (sku, warehouse_id),
            h.normalized_days > 0 AS has_normalized_history
        FROM historical h INNER JOIN future f USING (sku, warehouse_id)
    """)


def run():
    config = load_config()
    database = ROOT / config["paths"]["database"]
    enabled, low, high = get_settings(config)
    print(f"Weekly seasonality: enabled={enabled}, min={low}, max={high}")
    started = time.perf_counter()
    with duckdb.connect(str(database)) as con:
        con.execute("BEGIN TRANSACTION")
        try:
            create_seasonality_profiles(con, config)
            create_seasonality_adjusted_series(con)
            create_seasonality_statistics(con, config)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

        report(con, "1. SEASONALITY PROFILES", """
            SELECT COUNT(DISTINCT profile_id) AS unique_profiles,
                COUNT(*) AS coefficient_rows,
                MIN(raw_coefficient) AS min_raw_coefficient,
                MAX(raw_coefficient) AS max_raw_coefficient,
                COUNT(*) FILTER (WHERE effective_coefficient = 0) AS zero_coefficients,
                COUNT(*) FILTER (WHERE effective_coefficient < raw_coefficient
                    AND effective_coefficient > 0) AS reduced_nonzero_coefficients
            FROM weekly_seasonality_profiles
        """)
        report(con, "2. HISTORICAL SEASONALITY SUMMARY", """
            SELECT COUNT(*) AS total_rows, COUNT(DISTINCT sku) AS unique_sku,
                COUNT(normalized_sales) AS normalized_days,
                COUNT(*) FILTER (WHERE seasonal_day_excluded) AS excluded_days,
                COUNT(*) FILTER (WHERE normalized_sales > 0) AS positive_normalized_days,
                SUM(filtered_sales) AS filtered_sales,
                COALESCE(SUM(filtered_sales) FILTER (WHERE seasonal_day_excluded), 0)
                    AS excluded_sales,
                ROUND(SUM(normalized_sales), 4) AS normalized_sales
            FROM seasonality_adjusted_demand_series
        """)
        report(con, "3. SKU SEASONALITY SUMMARY", """
            SELECT COUNT(*) AS total_sku,
                COUNT(*) FILTER (WHERE historical_excluded_days > 0)
                    AS sku_with_excluded_history,
                COUNT(*) FILTER (WHERE NOT has_normalized_history)
                    AS sku_without_normalized_history,
                COUNT(*) FILTER (WHERE normalized_positive_days = 0)
                    AS sku_without_positive_normalized_sales,
                COUNT(*) FILTER (WHERE future_zero_days > 0)
                    AS sku_with_future_zero_days,
                COUNT(*) FILTER (WHERE future_zero_days = horizon_days)
                    AS sku_with_zero_future_horizon
            FROM sku_seasonality_statistics
        """)
        report(con, "4. FUTURE SEASONALITY SUMMARY", """
            SELECT MIN(forecast_start) AS first_date,
                MAX(forecast_end) AS last_date,
                SUM(horizon_days) AS future_days,
                SUM(future_zero_days) AS zero_days,
                ROUND(MIN(future_coefficient_mean), 4) AS min_mean_coefficient,
                ROUND(AVG(future_coefficient_mean), 4) AS avg_mean_coefficient,
                ROUND(MAX(future_coefficient_mean), 4) AS max_mean_coefficient
            FROM sku_seasonality_statistics
        """)
        report(con, "5. SEASONALITY INVARIANTS", """
            SELECT
                (SELECT COUNT(*) FROM filtered_demand_series) - COUNT(*)
                    AS row_count_difference,
                COUNT(*) FILTER (WHERE normalized_sales IS NOT NULL
                    AND (normalized_sales < 0 OR NOT isfinite(normalized_sales)))
                    AS invalid_values,
                COUNT(*) FILTER (WHERE seasonal_day_excluded <>
                    (normalized_sales IS NULL)) AS exclusion_mismatches,
                COUNT(*) FILTER (WHERE NOT seasonal_day_excluded
                    AND ((filtered_sales > 0) <> (normalized_sales > 0)))
                    AS altered_sale_frequency,
                (SELECT COUNT(*) FROM sku_seasonality_statistics s
                 JOIN working_sku p USING (sku, warehouse_id)
                 WHERE s.horizon_days <> p.horizon_days)
                    AS horizon_mismatches
            FROM seasonality_adjusted_demand_series
        """)
        con.execute("CHECKPOINT")
    print(f"Total elapsed: {time.perf_counter() - started:.2f} s")
    print("Weekly seasonality processing completed.")


if __name__ == "__main__":
    run()
