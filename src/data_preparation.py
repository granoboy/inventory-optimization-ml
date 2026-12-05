import time

import duckdb
import pandas as pd

from .data_loader import ROOT, load_config
from .data_validation import report


def create_working_views(con, config):
    history_end = pd.Timestamp(
        config["experiment"]["history_end_date"]
    ).date().isoformat()

    main_id = int(config["warehouse"]["main_id"])

    warehouse_ids = [
        main_id,
        *config["warehouse"]["child_ids"]
    ]

    contour = ", ".join(
        str(int(i)) for i in warehouse_ids
    )

    analysis_months = ", ".join(
        str(int(i))
        for i in config["selection"]["allowed_analysis_months"]
    )

    order_periods = ", ".join(
        str(int(i))
        for i in config["selection"]["allowed_order_period_days"]
    )

    con.execute(f"""
        CREATE OR REPLACE VIEW working_sku AS

        WITH parsed_parameters AS (
            SELECT
                *,
                TRY_CAST(
                    SPLIT_PART(order_schedule, ' - ', 1)
                    AS INTEGER
                ) AS order_period_days
            FROM sku_parameters
        ),

        eligible AS (
            SELECT *
            FROM parsed_parameters
            WHERE analysis_months IN ({analysis_months})
              AND order_period_days IN ({order_periods})
              AND extra_stock_days >= 0
        ),

        coverage AS (
            SELECT
                h.sku,
                BOOL_OR(
                    h.warehouse_id = {main_id}
                ) AS has_main_history,
                MIN(h.date) AS first_history_date,
                MAX(h.date) AS last_history_date,
                MAX(h.date) FILTER (
                    WHERE h.sales > 0
                ) AS last_sale_date
            FROM sales_history h
            INNER JOIN eligible e
                ON h.sku = e.sku
            WHERE h.warehouse_id IN ({contour})
          AND h.date <= DATE '{history_end}'
            GROUP BY h.sku
        )

        SELECT
            e.*,
            {main_id} AS warehouse_id,
            e.order_period_days + e.extra_stock_days
                AS horizon_days,
            RIGHT(TRIM(e.liquidity_group), 1) AS xyz,
            c.has_main_history,
            c.first_history_date,
            c.last_history_date,
            c.last_sale_date
        FROM eligible e
        INNER JOIN coverage c
            ON e.sku = c.sku
    """)

    con.execute(f"""
        CREATE OR REPLACE VIEW working_history AS

        SELECT
            h.sku,
            h.warehouse_id,
            h.date,
            h.sales,
            h.stock,
            h.reserved,
            h.stock - h.reserved AS free_stock,
            h.warehouse_id = {main_id} AS is_main
        FROM sales_history h
        INNER JOIN working_sku p
            ON h.sku = p.sku
        WHERE h.warehouse_id IN ({contour})
          AND h.date <= DATE '{history_end}'
    """)


def run():
    config = load_config()
    database = ROOT / config["paths"]["database"]

    calculation_date = pd.Timestamp(
        config["experiment"]["calculation_date"]
    )

    recent_start = (
        calculation_date - pd.DateOffset(
            months=config["demand"]["average_sales_period_months"]
        )
    ).date()

    started = time.perf_counter()

    with duckdb.connect(str(database)) as con:

        con.execute("BEGIN TRANSACTION")

        try:
            create_working_views(con, config)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

        report(con, "1. WORKING SKU SUMMARY", """
            SELECT
                COUNT(*) AS total_sku,
                COUNT(DISTINCT sku) AS unique_sku,
                COUNT(*) FILTER (
                    WHERE has_main_history
                ) AS with_main_history,
                COUNT(*) FILTER (
                    WHERE NOT has_main_history
                ) AS child_history_only,
                COUNT(*) FILTER (
                    WHERE last_sale_date IS NULL
                    OR last_sale_date < CAST(? AS DATE)
                ) AS without_recent_sales,
                MIN(horizon_days) AS min_horizon,
                MAX(horizon_days) AS max_horizon
            FROM working_sku
        """, [recent_start])

        report(con, "2. WORKING HISTORY SUMMARY", """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT sku) AS unique_sku,
                COUNT(DISTINCT warehouse_id) AS warehouses,
                MIN(date) AS first_date,
                MAX(date) AS last_date,
                COUNT(*) FILTER (
                    WHERE is_main
                ) AS main_rows,
                COUNT(*) FILTER (
                    WHERE NOT is_main
                ) AS child_rows
            FROM working_history
        """)

        report(con, "3. XYZ DISTRIBUTION", """
            SELECT
                xyz,
                COUNT(*) AS sku_count
            FROM working_sku
            GROUP BY xyz
            ORDER BY xyz
        """)

        report(con, "4. HORIZON DISTRIBUTION", """
            SELECT
                horizon_days,
                COUNT(*) AS sku_count
            FROM working_sku
            GROUP BY horizon_days
            ORDER BY horizon_days
        """)

        report(con, "5. ANALYSIS PERIOD DISTRIBUTION", """
            SELECT
                analysis_months,
                COUNT(*) AS sku_count
            FROM working_sku
            GROUP BY analysis_months
            ORDER BY analysis_months
        """)

    print(
        f"\nTotal elapsed: "
        f"{time.perf_counter() - started:.2f} s"
    )
    print("Working data preparation completed.")


if __name__ == "__main__":
    run()
