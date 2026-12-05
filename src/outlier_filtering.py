"""Upper-tail winsorization of the restored daily demand series."""
import time

import duckdb

from .data_loader import ROOT, load_config
from .data_validation import report


def create_outlier_statistics(con, config):
    ignore_zeros = config["demand"].get(
        "ignore_zero_sales_for_outliers", True
    )
    if not isinstance(ignore_zeros, bool):
        raise ValueError("ignore_zero_sales_for_outliers must be boolean.")

    invalid_values = con.execute("""
        SELECT COUNT(*) FROM restored_demand_series
        WHERE sales IS NULL OR sales < 0
    """).fetchone()[0]
    if invalid_values:
        raise ValueError("Restored sales must be nonnegative and known.")

    invalid_parameters = con.execute("""
        WITH keys AS (
            SELECT DISTINCT sku, warehouse_id FROM restored_demand_series
        )
        SELECT COUNT(*) FROM (
            SELECT k.sku, k.warehouse_id
            FROM keys k
            LEFT JOIN working_sku p USING (sku, warehouse_id)
            GROUP BY k.sku, k.warehouse_id
            HAVING COUNT(p.sku) <> 1
                OR COUNT(TRY_CAST(p.outlier_filter_pct AS DOUBLE)) <> 1
                OR MIN(TRY_CAST(p.outlier_filter_pct AS DOUBLE))
                    NOT BETWEEN 0 AND 20
        )
    """).fetchone()[0]
    if invalid_parameters:
        raise ValueError(
            "Every restored SKU-warehouse must have exactly one "
            "outlier_filter_pct in [0, 20]."
        )

    con.execute("""
        CREATE OR REPLACE TABLE sku_outlier_statistics AS
        WITH base AS (
            SELECT
                sku,
                warehouse_id,
                COUNT(*) AS series_days,
                COUNT(*) FILTER (WHERE sales > 0) AS positive_days,
                MIN(series_index) FILTER (WHERE sales > 0)
                    AS first_positive_index,
                LIST(sales ORDER BY sales DESC)
                    FILTER (WHERE sales > 0) AS positive_sales
            FROM restored_demand_series
            GROUP BY sku, warehouse_id
        ),
        settings AS (
            SELECT b.*,
                CAST(p.outlier_filter_pct AS DOUBLE) AS outlier_filter_pct,
                CAST(? AS BOOLEAN) AS ignore_zero_sales
            FROM base b
            INNER JOIN working_sku p USING (sku, warehouse_id)
        ),
        counts AS (
            SELECT *,
                CASE
                    WHEN ignore_zero_sales THEN positive_days
                    WHEN first_positive_index IS NULL THEN 0
                    ELSE series_days - first_positive_index + 1
                END AS filter_base_days
            FROM settings
        ),
        requested AS (
            SELECT *,
                CASE
                    WHEN positive_days < 3 OR outlier_filter_pct = 0 THEN 0
                    ELSE CAST(CEIL(filter_base_days * outlier_filter_pct / 100)
                        AS BIGINT)
                END AS requested_filter_days
            FROM counts
        ),
        bounds AS (
            SELECT
                sku,
                warehouse_id,
                series_days,
                positive_days,
                first_positive_index,
                ignore_zero_sales,
                outlier_filter_pct,
                filter_base_days,
                requested_filter_days,
                CASE WHEN requested_filter_days > 0 THEN
                    positive_sales[LEAST(requested_filter_days + 1,
                                        positive_days)]
                END AS cap_sales
            FROM requested
        ),
        impacts AS (
            SELECT
                b.*,
                COUNT(*) FILTER (WHERE r.sales > b.cap_sales)
                    AS actual_filtered_days,
                SUM(r.sales) AS sales_before,
                SUM(CASE WHEN r.sales > b.cap_sales
                         THEN b.cap_sales ELSE r.sales END) AS sales_after
            FROM bounds b
            INNER JOIN restored_demand_series r USING (sku, warehouse_id)
            GROUP BY ALL
        )
        SELECT *,
            sales_before - sales_after AS removed_sales,
            CASE
                WHEN outlier_filter_pct = 0 THEN 'disabled'
                WHEN positive_days < 3 THEN 'insufficient_positive_days'
                WHEN actual_filtered_days = 0 THEN 'no_change'
                ELSE 'filtered'
            END AS outlier_status
        FROM impacts
    """, [ignore_zeros])


def create_filtered_demand_series(con):
    con.execute("""
        CREATE OR REPLACE TABLE filtered_demand_series AS
        SELECT r.*,
            CASE WHEN r.sales > s.cap_sales
                 THEN s.cap_sales ELSE r.sales END AS filtered_sales,
            COALESCE(r.sales > s.cap_sales, FALSE) AS is_outlier
        FROM restored_demand_series r
        INNER JOIN sku_outlier_statistics s USING (sku, warehouse_id)
        ORDER BY r.sku, r.warehouse_id, r.series_index
    """)


def run():
    config = load_config()
    database = ROOT / config["paths"]["database"]
    started = time.perf_counter()
    with duckdb.connect(str(database)) as con:
        print("Filtering upper sales outliers...", flush=True)
        con.execute("BEGIN TRANSACTION")
        try:
            create_outlier_statistics(con, config)
            create_filtered_demand_series(con)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

        report(con, "1. FILTERING STATUS", """
            SELECT
                outlier_status,
                COUNT(*) AS sku_count,
                SUM(series_days) AS series_days,
                SUM(positive_days) AS positive_days,
                SUM(requested_filter_days) AS requested_filter_days,
                SUM(actual_filtered_days) AS actual_filtered_days,
                SUM(sales_before) AS sales_before,
                SUM(sales_after) AS sales_after,
                SUM(removed_sales) AS removed_sales
            FROM sku_outlier_statistics
            GROUP BY outlier_status ORDER BY outlier_status
        """)
        report(con, "2. FILTERED DEMAND SUMMARY", """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT sku) AS unique_sku,
                COUNT(*) FILTER (WHERE is_outlier) AS changed_days,
                SUM(sales) AS sales_before,
                SUM(filtered_sales) AS sales_after,
                ROUND(100.0 * SUM(sales - filtered_sales)
                    / NULLIF(SUM(sales), 0), 4) AS removed_sales_pct
            FROM filtered_demand_series
        """)
        report(con, "3. REQUESTED FILTER DAYS DISTRIBUTION", """
            SELECT
                requested_filter_days,
                COUNT(*) AS sku_count,
                SUM(actual_filtered_days) AS actual_filtered_days
            FROM sku_outlier_statistics
            GROUP BY requested_filter_days ORDER BY requested_filter_days
        """)
        report(con, "4. FILTERING INVARIANTS", """
            SELECT
                (SELECT COUNT(*) FROM restored_demand_series)
                    - COUNT(*) AS row_count_difference,
                COUNT(*) FILTER (WHERE filtered_sales IS NULL
                    OR filtered_sales < 0 OR filtered_sales > sales)
                    AS invalid_values,
                COUNT(*) FILTER (WHERE (sales = 0 AND filtered_sales <> 0)
                    OR (sales > 0 AND filtered_sales < 1))
                    AS altered_sale_frequency,
                COUNT(*) FILTER (WHERE is_outlier <> (sales > filtered_sales))
                    AS flag_mismatches
            FROM filtered_demand_series
        """)
        con.execute("CHECKPOINT")
    print(f"Total elapsed: {time.perf_counter() - started:.2f} s")
    print("Outlier filtering completed.")


if __name__ == "__main__":
    run()
