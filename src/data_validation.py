import time

import duckdb

from .data_loader import ROOT, load_config


def report(con, title, sql, params=None):
    print(f"\n=== {title} ===", flush=True)
    started = time.perf_counter()

    df = con.execute(sql, params or []).fetchdf()

    print(df.to_string(index=False))
    print(f"Elapsed: {time.perf_counter() - started:.2f} s")


def run():
    config = load_config()
    database = ROOT / config["paths"]["database"]

    main_id = config["warehouse"]["main_id"]
    child_ids = config["warehouse"]["child_ids"]
    warehouse_ids = [main_id] + child_ids

    with duckdb.connect(str(database), read_only=True) as con:

        report(con, "1. HISTORY SUMMARY", """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT sku) AS unique_sku,
                COUNT(DISTINCT warehouse_id) AS warehouses,
                MIN(date) AS first_date,
                MAX(date) AS last_date
            FROM sales_history
        """)

        report(con, "2. HISTORY MISSING VALUES", """
            SELECT
                COUNT(*) FILTER (
                    WHERE sku IS NULL OR TRIM(sku) = ''
                ) AS missing_sku,
                COUNT(*) FILTER (
                    WHERE warehouse_id IS NULL
                ) AS missing_warehouse,
                COUNT(*) FILTER (
                    WHERE date IS NULL
                ) AS missing_date,
                COUNT(*) FILTER (
                    WHERE sales IS NULL
                ) AS missing_sales,
                COUNT(*) FILTER (
                    WHERE stock IS NULL
                ) AS missing_stock,
                COUNT(*) FILTER (
                    WHERE reserved IS NULL
                ) AS missing_reserved
            FROM sales_history
        """)

        report(con, "3. HISTORY DUPLICATES", """
            SELECT
                COUNT(*) AS duplicate_keys,
                COALESCE(SUM(n - 1), 0) AS extra_rows
            FROM (
                SELECT sku, warehouse_id, date, COUNT(*) AS n
                FROM sales_history
                GROUP BY sku, warehouse_id, date
                HAVING COUNT(*) > 1
            )
        """)

        report(con, "4. HISTORY ANOMALIES", """
            SELECT
                COUNT(*) FILTER (
                    WHERE sales < 0
                ) AS negative_sales,
                COUNT(*) FILTER (
                    WHERE stock < 0
                ) AS negative_stock,
                COUNT(*) FILTER (
                    WHERE reserved < 0
                ) AS negative_reserved,
                COUNT(*) FILTER (
                    WHERE stock - reserved < 0
                ) AS negative_free_stock,
                MIN(sales) AS min_sales,
                MAX(sales) AS max_sales,
                MIN(stock) AS min_stock,
                MAX(stock) AS max_stock
            FROM sales_history
        """)

        report(con, "5. PARAMETER SUMMARY", """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT sku) AS unique_sku,
                COUNT(DISTINCT warehouse_name) AS warehouses,
                COUNT(*) FILTER (
                    WHERE sku IS NULL OR TRIM(sku) = ''
                ) AS missing_sku,
                COUNT(*) FILTER (
                    WHERE order_schedule IS NULL
                    OR TRIM(order_schedule) = ''
                ) AS missing_schedule,
                COUNT(*) FILTER (
                    WHERE weekly_seasonality IS NULL
                    OR TRIM(weekly_seasonality) = ''
                ) AS missing_seasonality,
                COUNT(DISTINCT weekly_seasonality)
                    AS unique_seasonality_profiles
            FROM sku_parameters
        """)

        report(con, "6. ANALYSIS PERIODS", """
            SELECT
                analysis_months,
                COUNT(*) AS sku_count
            FROM sku_parameters
            GROUP BY analysis_months
            ORDER BY analysis_months
        """)

        report(con, "7. ORDER SCHEDULES", """
            SELECT
                order_schedule,
                COUNT(*) AS sku_count
            FROM sku_parameters
            GROUP BY order_schedule
            ORDER BY sku_count DESC
        """)

        report(con, "8. PARAMETER SETTINGS", """
            SELECT
                include_child_sales,
                actual_period_days,
                min_sales_days,
                shortage_threshold_pct,
                outlier_filter_pct,
                restore_demand,
                COUNT(*) AS sku_count
            FROM sku_parameters
            GROUP BY ALL
            ORDER BY sku_count DESC
        """)

        report(con, "9. SKU MATCHING", """
            WITH history_sku AS (
                SELECT DISTINCT sku
                FROM sales_history
            )
            SELECT
                COUNT(*) AS parameter_rows,
                COUNT(h.sku) AS matched,
                COUNT(*) - COUNT(h.sku) AS unmatched
            FROM sku_parameters p
            LEFT JOIN history_sku h
                ON p.sku = h.sku
        """)

        report(con, "10. UNKNOWN WAREHOUSE IDS", """
            SELECT
                h.warehouse_id,
                COUNT(*) AS history_rows
            FROM sales_history h
            LEFT JOIN warehouses w
                ON h.warehouse_id = w.warehouse_id
            WHERE w.warehouse_id IS NULL
            GROUP BY h.warehouse_id
        """)

        report(con, "11. PARAMETER WAREHOUSE MATCHING", """
            SELECT
                p.warehouse_name,
                w.warehouse_id,
                COUNT(*) AS sku_count
            FROM sku_parameters p
            LEFT JOIN warehouses w
                ON p.warehouse_name = w.warehouse_name
            GROUP BY p.warehouse_name, w.warehouse_id
        """)

        report(con, "12. WAREHOUSE CONTOUR", """
            SELECT
                w.warehouse_id,
                w.warehouse_name,
                COUNT(h.warehouse_id) AS history_rows,
                COUNT(DISTINCT h.sku) AS unique_sku,
                MIN(h.date) AS first_date,
                MAX(h.date) AS last_date
            FROM warehouses w
            LEFT JOIN sales_history h
                ON w.warehouse_id = h.warehouse_id
            WHERE w.warehouse_id IN (
                SELECT UNNEST(?)
            )
            GROUP BY w.warehouse_id, w.warehouse_name
            ORDER BY w.warehouse_id
        """, [warehouse_ids])

        report(con, "13. ELIGIBLE SKU", """
            SELECT
                COUNT(*) AS total_sku,
                COUNT(*) FILTER (
                    WHERE analysis_months = 12
                ) AS excluded_12_months,
                COUNT(*) FILTER (
                    WHERE analysis_months IN (1, 2, 3, 4)
                    AND order_schedule IS NOT NULL
                    AND TRIM(order_schedule) <> ''
                ) AS preliminary_eligible_sku
            FROM sku_parameters
        """)

    print("\nData validation completed.")


if __name__ == "__main__":
    run()
