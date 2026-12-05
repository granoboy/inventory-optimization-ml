"""Candidate screening for manual demand-forecast report acquisition."""
import time

import duckdb

from .data_loader import ROOT, load_config
from .data_validation import report
from .time_series import get_history_bounds


def create_report_candidates(con, config):
    """Screen using aggregated demand; keep uncertain cases in a reserve pool."""
    _, history_end = get_history_bounds(config)
    invalid = con.execute("""
        SELECT COUNT(*) FROM sku_seasonality_statistics s
        LEFT JOIN working_sku p USING (sku, warehouse_id)
        WHERE p.actual_period_days IS NULL OR p.actual_period_days <= 0
            OR p.min_sales_days IS NULL OR p.min_sales_days < 0
            OR p.actual_period_days <> FLOOR(p.actual_period_days)
            OR p.min_sales_days <> FLOOR(p.min_sales_days)
    """).fetchone()[0]
    if invalid:
        raise ValueError("Invalid actuality parameters for report candidate.")

    con.execute("""
        CREATE OR REPLACE TABLE sku_report_eligibility AS
        WITH base AS (
            SELECT s.*, p.xyz, p.analysis_months, p.actual_period_days,
                p.min_sales_days, p.order_period_days, p.extra_stock_days
            FROM sku_seasonality_statistics s
            JOIN working_sku p USING (sku, warehouse_id)
        ), all_history AS (
            SELECT b.sku, b.warehouse_id,
                COUNT(DISTINCT h.date) FILTER (WHERE h.sales > 0)
                    AS lifetime_positive_days,
                MIN(h.date) FILTER (WHERE h.sales > 0) AS first_sale_date,
                COUNT(DISTINCT h.date) FILTER (
                    WHERE h.sales > 0 AND h.date >
                    CAST(? AS DATE) - CAST(b.actual_period_days AS INTEGER)
                ) AS recent_positive_days
            FROM base b
            LEFT JOIN working_history h ON h.sku = b.sku
                AND h.date <= CAST(? AS DATE)
            GROUP BY b.sku, b.warehouse_id
        ), classified AS (
            SELECT b.sku, b.warehouse_id, b.actual_period_days,
                d.date, d.sales, d.is_shortage,
                COUNT(*) FILTER (WHERE d.is_shortage = FALSE) OVER (
                    PARTITION BY b.sku, b.warehouse_id
                    ORDER BY d.date DESC ROWS UNBOUNDED PRECEDING
                ) AS nonshortage_day_number
            FROM base b
            JOIN demand_time_series d USING (sku, warehouse_id)
            WHERE d.date <= CAST(? AS DATE)
        ), adjusted AS (
            SELECT sku, warehouse_id,
                COUNT(*) FILTER (WHERE is_shortage = FALSE
                    AND nonshortage_day_number <= actual_period_days)
                    AS known_nonshortage_days,
                COUNT(*) FILTER (WHERE is_shortage = FALSE
                    AND nonshortage_day_number <= actual_period_days AND sales > 0)
                    AS adjusted_positive_days,
                MIN(date) FILTER (WHERE is_shortage = FALSE
                    AND nonshortage_day_number <= actual_period_days)
                    AS adjusted_period_start,
                COUNT(*) FILTER (WHERE is_shortage IS NULL
                    AND nonshortage_day_number < actual_period_days)
                    AS unknown_days_in_adjusted_period
            FROM classified
            GROUP BY sku, warehouse_id
        ), metrics AS (
            SELECT b.*, h.lifetime_positive_days, h.first_sale_date,
                h.recent_positive_days,
                COALESCE(a.known_nonshortage_days, 0) AS known_nonshortage_days,
                COALESCE(a.adjusted_positive_days, 0) AS adjusted_positive_days,
                a.adjusted_period_start,
                COALESCE(a.unknown_days_in_adjusted_period, 0)
                    AS unknown_days_in_adjusted_period
            FROM base b JOIN all_history h USING (sku, warehouse_id)
            LEFT JOIN adjusted a USING (sku, warehouse_id)
        ), labeled AS (
            SELECT *,
                recent_positive_days >= min_sales_days AS raw_actuality_pass,
                adjusted_positive_days >= min_sales_days AS adjusted_actuality_pass,
                CASE
                    WHEN normalized_days = 0 THEN 'no_normalized_history'
                    WHEN normalized_positive_days = 0 THEN 'no_positive_normalized_sales'
                    WHEN future_coefficient_sum <= 0 THEN 'zero_forecast_horizon'
                    WHEN lifetime_positive_days < 3 THEN 'insufficient_lifetime_sales'
                    WHEN recent_positive_days >= min_sales_days
                         AND adjusted_positive_days >= min_sales_days THEN 'candidate'
                    WHEN recent_positive_days >= min_sales_days
                         OR adjusted_positive_days >= min_sales_days THEN 'reserve_actuality_disagreement'
                    WHEN known_nonshortage_days < actual_period_days
                         OR unknown_days_in_adjusted_period > 0 THEN 'reserve_uncertain_actuality'
                    ELSE 'insufficient_recent_sales'
                END AS report_status
            FROM metrics
        )
        SELECT *, report_status = 'candidate' AS is_report_candidate,
            starts_with(report_status, 'reserve_') AS is_report_reserve
        FROM labeled
    """, [history_end, history_end, history_end])

    con.execute("""
        CREATE OR REPLACE VIEW report_candidates AS
        SELECT * FROM sku_report_eligibility WHERE is_report_candidate
    """)
    con.execute("""
        CREATE OR REPLACE VIEW report_candidate_reserve AS
        SELECT * FROM sku_report_eligibility WHERE is_report_reserve
    """)


def run():
    config = load_config()
    database = ROOT / config["paths"]["database"]
    start = time.perf_counter()
    with duckdb.connect(str(database)) as con:
        con.execute("BEGIN TRANSACTION")
        try:
            create_report_candidates(con, config)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        report(con, "1. REPORT ELIGIBILITY", """
            SELECT report_status, COUNT(*) AS sku_count,
                ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct
            FROM sku_report_eligibility
            GROUP BY report_status ORDER BY report_status
        """)
        report(con, "2. CANDIDATE COVERAGE BY XYZ AND ANALYSIS PERIOD", """
            SELECT xyz, analysis_months, COUNT(*) AS total_sku,
                COUNT(*) FILTER (WHERE is_report_candidate) AS candidates,
                COUNT(*) FILTER (WHERE is_report_reserve) AS reserve,
                COUNT(*) FILTER (WHERE is_report_candidate
                    AND normalized_positive_days < 3) AS candidates_with_few_analysis_sales
            FROM sku_report_eligibility
            GROUP BY xyz, analysis_months ORDER BY xyz, analysis_months
        """)
        report(con, "3. CANDIDATE COVERAGE BY HORIZON", """
            SELECT horizon_days, COUNT(*) AS total_sku,
                COUNT(*) FILTER (WHERE is_report_candidate) AS candidates,
                COUNT(*) FILTER (WHERE is_report_reserve) AS reserve
            FROM sku_report_eligibility GROUP BY horizon_days ORDER BY horizon_days
        """)
        report(con, "4. ACTUALITY DIAGNOSTICS", """
            SELECT COUNT(*) AS total_sku,
                COUNT(*) FILTER (WHERE lifetime_positive_days < 3) AS fewer_than_3_lifetime_sales_days,
                COUNT(*) FILTER (WHERE raw_actuality_pass) AS raw_actuality_pass,
                COUNT(*) FILTER (WHERE adjusted_actuality_pass) AS adjusted_actuality_pass,
                COUNT(*) FILTER (WHERE known_nonshortage_days < actual_period_days) AS incomplete_adjusted_window,
                COUNT(*) FILTER (WHERE raw_actuality_pass <> adjusted_actuality_pass) AS disagreement,
                COUNT(*) FILTER (WHERE is_report_candidate) AS candidates,
                COUNT(*) FILTER (WHERE is_report_reserve) AS reserve
            FROM sku_report_eligibility
        """)
        report(con, "5. ELIGIBILITY INVARIANTS", """
            SELECT
                (SELECT COUNT(*) FROM sku_seasonality_statistics) - COUNT(*) AS row_count_difference,
                COUNT(*) - COUNT(DISTINCT (sku, warehouse_id)) AS duplicate_keys,
                COUNT(*) FILTER (WHERE is_report_candidate AND
                    (normalized_positive_days = 0 OR normalized_days = 0
                    OR future_coefficient_sum <= 0 OR lifetime_positive_days < 3
                    OR NOT raw_actuality_pass OR NOT adjusted_actuality_pass)) AS invalid_candidates,
                COUNT(*) FILTER (WHERE is_report_candidate AND is_report_reserve) AS overlapping_pools,
                COUNT(*) FILTER (WHERE known_nonshortage_days > actual_period_days
                    OR adjusted_positive_days > known_nonshortage_days
                    OR recent_positive_days > lifetime_positive_days) AS invalid_counts
            FROM sku_report_eligibility
        """)
        con.execute("CHECKPOINT")
    print(f"Total elapsed: {time.perf_counter() - start:.2f} s")
    print("Report candidate screening completed.")


if __name__ == "__main__":
    run()
