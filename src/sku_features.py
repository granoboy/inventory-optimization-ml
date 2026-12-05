"""Feature space for selecting representative FN demand forecast reports.

Every row describes one eligible SKU-warehouse at the experiment date.
No FN curve, future observed sales, or target service level is used.
"""
import time

import duckdb

from .data_loader import ROOT, load_config
from .data_validation import report


# Inputs to the next selection stage. Diagnostic/redundant fields are retained
# in the table but not used as additional independent distance dimensions.
SELECTION_FEATURES = (
    "analysis_days",
    "horizon_days",
    "expected_horizon_demand",
    "adi",
    "positive_cv2",
    "max_sale_share",
    "late_sales_share",
    "longest_zero_run_share",
    "shortage_share",
    "future_coefficient_mean",
    "future_coefficient_cv",
)


def create_sku_features(con):
    con.execute("""
        CREATE OR REPLACE TABLE sku_curve_features AS
        WITH selected AS (
            SELECT * FROM sku_report_eligibility
            WHERE is_report_candidate OR is_report_reserve
        ), active AS (
            SELECT d.sku, d.warehouse_id, d.series_index, d.source_date,
                d.normalized_sales AS x,
                ROW_NUMBER() OVER (
                    PARTITION BY d.sku, d.warehouse_id ORDER BY d.series_index
                ) AS active_index,
                COUNT(*) OVER (PARTITION BY d.sku, d.warehouse_id) AS n
            FROM seasonality_adjusted_demand_series d
            JOIN selected s USING (sku, warehouse_id)
            WHERE d.normalized_sales IS NOT NULL
        ), positives AS (
            SELECT sku, warehouse_id, active_index,
                active_index - LAG(active_index) OVER (
                    PARTITION BY sku, warehouse_id ORDER BY active_index
                ) AS interval_days
            FROM active WHERE x > 0
        ), gaps AS (
            SELECT sku, warehouse_id,
                MIN(active_index) AS first_active_sale_index,
                MAX(interval_days) AS max_interval_days,
                AVG(interval_days) AS mean_inter_sale_gap,
                STDDEV_POP(interval_days) / NULLIF(AVG(interval_days), 0)
                    AS inter_sale_gap_cv
            FROM positives GROUP BY sku, warehouse_id
        ), stats AS (
            SELECT sku, warehouse_id,
                COUNT(*) AS active_days,
                COUNT(*) FILTER (WHERE x > 0) AS positive_days,
                SUM(x) AS total_normalized_sales,
                AVG(x) AS daily_mean,
                STDDEV_POP(x) AS daily_std,
                AVG(x) FILTER (WHERE x > 0) AS positive_mean,
                STDDEV_POP(x) FILTER (WHERE x > 0) AS positive_std,
                QUANTILE_CONT(x, 0.5) FILTER (WHERE x > 0) AS positive_median,
                QUANTILE_CONT(x, 0.9) FILTER (WHERE x > 0) AS positive_p90,
                MAX(x) AS daily_max,
                COALESCE(SUM(x) FILTER (WHERE active_index > FLOOR(n / 2.0)), 0)
                    / NULLIF(SUM(x), 0) AS late_sales_share,
                MAX(active_index) - MAX(active_index) FILTER (WHERE x > 0)
                    AS trailing_zero_days,
                MAX(source_date) FILTER (WHERE x > 0) AS last_positive_source_date
            FROM active GROUP BY sku, warehouse_id
        )
        SELECT s.sku, s.warehouse_id, s.report_status,
            s.is_report_candidate, s.is_report_reserve, s.xyz,
            s.analysis_months, a.analysis_days, s.order_period_days,
            s.extra_stock_days, s.horizon_days, s.forecast_start, s.forecast_end,
            p.profile_id,
            t.* EXCLUDE (sku, warehouse_id),
            CAST(t.positive_days AS DOUBLE) / t.active_days AS positive_day_share,
            1.0 - CAST(t.positive_days AS DOUBLE) / t.active_days AS zero_day_share,
            CAST(t.active_days AS DOUBLE) / t.positive_days AS adi,
            POW(t.positive_std / NULLIF(t.positive_mean, 0), 2) AS positive_cv2,
            t.daily_std / NULLIF(t.daily_mean, 0) AS daily_cv,
            t.daily_max / NULLIF(t.total_normalized_sales, 0) AS max_sale_share,
            t.daily_max / NULLIF(t.positive_mean, 0) AS peak_to_positive_mean,
            g.mean_inter_sale_gap, g.inter_sale_gap_cv,
            GREATEST(g.first_active_sale_index - 1,
                     COALESCE(g.max_interval_days - 1, 0), t.trailing_zero_days)
                AS longest_zero_run,
            CAST(GREATEST(g.first_active_sale_index - 1,
                     COALESCE(g.max_interval_days - 1, 0), t.trailing_zero_days) AS DOUBLE)
                / t.active_days AS longest_zero_run_share,
            a.restoration_status, a.shortage_days, a.shortage_pct / 100.0 AS shortage_share,
            s.historical_excluded_days,
            o.actual_filtered_days, o.removed_sales,
            CAST(o.removed_sales AS DOUBLE) / NULLIF(o.sales_before, 0) AS removed_sales_share,
            s.historical_mean_coefficient,
            s.future_zero_days,
            s.future_coefficient_sum, s.future_coefficient_mean,
            s.future_coefficient_min, s.future_coefficient_max,
            s.future_coefficient_std,
            s.future_coefficient_std / NULLIF(s.future_coefficient_mean, 0)
                AS future_coefficient_cv,
            t.daily_mean * s.future_coefficient_sum AS expected_horizon_demand,
            s.lifetime_positive_days, s.recent_positive_days, s.adjusted_positive_days
        FROM selected s
        JOIN stats t USING (sku, warehouse_id)
        JOIN gaps g USING (sku, warehouse_id)
        JOIN sku_analysis_statistics a USING (sku, warehouse_id)
        JOIN sku_outlier_statistics o USING (sku, warehouse_id)
        JOIN sku_seasonality_profiles p USING (sku, warehouse_id)
    """)
    checks = con.execute("""
        SELECT
            (SELECT COUNT(*) FROM sku_report_eligibility
             WHERE is_report_candidate OR is_report_reserve) - COUNT(*) AS missing_rows,
            COUNT(*) - COUNT(DISTINCT (sku, warehouse_id)) AS duplicate_keys,
            COUNT(*) FILTER (
                WHERE active_days <= 0 OR positive_days <= 0
                    OR positive_days > active_days
                    OR active_days + historical_excluded_days <> analysis_days
                    OR adi < 1 OR positive_cv2 < 0 OR expected_horizon_demand <= 0
                    OR max_sale_share NOT BETWEEN 0 AND 1
                    OR late_sales_share NOT BETWEEN 0 AND 1
                    OR longest_zero_run_share NOT BETWEEN 0 AND 1
                    OR shortage_share NOT BETWEEN 0 AND 1
                    OR horizon_days <> order_period_days + extra_stock_days
            ) AS invalid_counts
        FROM sku_curve_features
    """).fetchone()
    predicates = " OR ".join(
        f"{f} IS NULL OR NOT isfinite(CAST({f} AS DOUBLE))"
        for f in SELECTION_FEATURES
    )
    invalid = con.execute(
        f"SELECT COUNT(*) FROM sku_curve_features WHERE {predicates}"
    ).fetchone()[0]
    mismatch = con.execute("""
        SELECT COUNT(*) FROM sku_curve_features f
        JOIN sku_report_eligibility s USING (sku, warehouse_id)
        WHERE f.active_days <> s.normalized_days
            OR f.positive_days <> s.normalized_positive_days
            OR ABS(f.total_normalized_sales - s.normalized_sales_total)
                > 1e-8 * GREATEST(1, ABS(s.normalized_sales_total))
    """).fetchone()[0]
    if any(checks) or invalid or mismatch:
        raise ValueError(f"Feature integrity check failed: {checks}, "
                         f"nonfinite={invalid}, input_mismatch={mismatch}")
    return (*checks, invalid, mismatch)


def run():
    config = load_config()
    started = time.perf_counter()
    with duckdb.connect(str(ROOT / config["paths"]["database"])) as con:
        con.execute("BEGIN TRANSACTION")
        try:
            checks = create_sku_features(con)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        report(con, "1. FEATURE COVERAGE", """
            SELECT report_status, COUNT(*) AS sku_count,
                COUNT(*) FILTER (WHERE positive_days = 1) AS one_positive_day,
                COUNT(*) FILTER (WHERE positive_days = 2) AS two_positive_days,
                COUNT(DISTINCT horizon_days) AS horizons,
                COUNT(DISTINCT profile_id) AS seasonal_profiles
            FROM sku_curve_features
            GROUP BY report_status ORDER BY report_status
        """)
        report(con, "2. SELECTION FEATURE DISTRIBUTIONS", f"""
            WITH long AS (
                SELECT * FROM (
                    SELECT {", ".join(f"CAST({col} AS DOUBLE) AS {col}" for col in SELECTION_FEATURES)}
                    FROM sku_curve_features WHERE is_report_candidate
                ) UNPIVOT (value FOR feature IN ({", ".join(SELECTION_FEATURES)}))
            )
            SELECT feature, ROUND(MIN(value), 4) AS min,
                ROUND(QUANTILE_CONT(value, 0.05), 4) AS p05,
                ROUND(MEDIAN(value), 4) AS median,
                ROUND(QUANTILE_CONT(value, 0.95), 4) AS p95,
                ROUND(MAX(value), 4) AS max,
                COUNT(DISTINCT value) AS distinct_values
            FROM long GROUP BY feature ORDER BY feature
        """)
        report(con, "3. DEMAND SHAPE BY XYZ", """
            SELECT xyz, COUNT(*) AS sku_count,
                ROUND(MEDIAN(adi), 4) AS median_adi,
                ROUND(MEDIAN(positive_cv2), 4) AS median_positive_cv2,
                ROUND(MEDIAN(expected_horizon_demand), 4) AS median_expected_horizon_demand,
                ROUND(QUANTILE_CONT(expected_horizon_demand, 0.95), 4) AS p95_expected_horizon_demand
            FROM sku_curve_features WHERE is_report_candidate
            GROUP BY xyz ORDER BY xyz
        """)
        report(con, "4. INTEGRITY CHECKS", """
            SELECT ? AS missing_rows, ? AS duplicate_keys, ? AS invalid_counts,
                ? AS invalid_selection_features, ? AS input_mismatches
        """, list(checks))
        con.execute("CHECKPOINT")
    print(f"Total elapsed: {time.perf_counter() - started:.2f} s")
    print("SKU feature space created successfully.")


if __name__ == "__main__":
    run()
