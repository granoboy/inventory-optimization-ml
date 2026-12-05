import time

import duckdb
import pandas as pd

from .data_loader import ROOT, load_config
from .data_preparation import create_working_views
from .data_validation import report


def get_classification_bounds(config):
    calculation_date = pd.Timestamp(
        config["experiment"]["calculation_date"]
    ).normalize()

    history_end = pd.Timestamp(
        config["experiment"]["history_end_date"]
    ).normalize()

    if history_end != calculation_date - pd.Timedelta(days=1):
        raise ValueError(
            "History must end one day before calculation date."
        )

    average_sales_months = int(
        config["demand"]["average_sales_period_months"]
    )

    max_analysis_months = max(
        config["selection"]["allowed_analysis_months"]
    )

    if average_sales_months <= 0 or max_analysis_months <= 0:
        raise ValueError("History periods must be positive.")

    history_months = max(
        average_sales_months,
        3 * max_analysis_months
    )

    history_start = calculation_date - pd.DateOffset(
        months=history_months
    )

    return history_start.date(), history_end.date()


def get_history_bounds(config):
    """Include the full lookback before the first classifiable day."""
    classification_start, history_end = get_classification_bounds(config)
    history_start = pd.Timestamp(classification_start) - pd.DateOffset(
        months=int(config["demand"]["average_sales_period_months"])
    )
    return history_start.date(), history_end


def create_daily_time_series(con, config):
    history_start, history_end = get_history_bounds(config)

    main_id = int(config["warehouse"]["main_id"])

    start = history_start.isoformat()
    end = history_end.isoformat()

    con.execute(f"""
        CREATE OR REPLACE TABLE daily_time_series AS

        WITH calendar AS (
            SELECT CAST(day AS DATE) AS date
            FROM generate_series(
                DATE '{start}',
                DATE '{end}',
                INTERVAL 1 DAY
            ) AS t(day)
        ),

        daily_sales AS (
            SELECT
                sku,
                date,
                CAST(SUM(sales) AS BIGINT) AS sales
            FROM working_history
            WHERE date BETWEEN DATE '{start}'
                           AND DATE '{end}'
            GROUP BY sku, date
        ),

        daily_stock AS (
            SELECT
                sku,
                date,
                free_stock
            FROM working_history
            WHERE is_main
              AND date BETWEEN DATE '{start}'
                           AND DATE '{end}'
        ),

        initial_stock AS (
            SELECT
                sku,
                ARG_MAX(free_stock, date) AS initial_free_stock
            FROM working_history
            WHERE is_main
              AND date < DATE '{start}'
            GROUP BY sku
        ),

        sku_calendar AS (
            SELECT
                p.sku,
                c.date
            FROM working_sku p
            CROSS JOIN calendar c
        ),

        combined AS (
            SELECT
                c.sku,
                c.date,
                COALESCE(s.sales, 0) AS sales,
                st.free_stock AS observed_free_stock,
                i.initial_free_stock
            FROM sku_calendar c
            LEFT JOIN daily_sales s
                ON c.sku = s.sku
               AND c.date = s.date
            LEFT JOIN daily_stock st
                ON c.sku = st.sku
               AND c.date = st.date
            LEFT JOIN initial_stock i
                ON c.sku = i.sku
        ),

        restored AS (
            SELECT
                sku,
                date,
                sales,
                COALESCE(
                    LAST_VALUE(
                        observed_free_stock IGNORE NULLS
                    ) OVER (
                        PARTITION BY sku
                        ORDER BY date
                        ROWS BETWEEN UNBOUNDED PRECEDING
                                 AND CURRENT ROW
                    ),
                    initial_free_stock
                ) AS free_stock
            FROM combined
        )

        SELECT
            sku,
            {main_id} AS warehouse_id,
            date,
            sales,
            free_stock,
            free_stock IS NOT NULL AS stock_known
        FROM restored
        ORDER BY sku, date
    """)


def run():
    config = load_config()
    database = ROOT / config["paths"]["database"]

    history_start, history_end = get_history_bounds(config)

    calendar_days = (history_end - history_start).days + 1

    print("\n=== TIME SERIES CONFIGURATION ===")
    print(f"History start: {history_start}")
    print(f"History end: {history_end}")
    print(f"Calendar days: {calendar_days}")
    classification_start, _ = get_classification_bounds(config)
    print(f"Shortage classification start: {classification_start}")

    started = time.perf_counter()

    with duckdb.connect(str(database)) as con:

        con.execute("BEGIN TRANSACTION")

        try:
            print("\nRefreshing working views...", flush=True)

            create_working_views(con, config)

            print(
                "Creating daily time series...",
                flush=True
            )

            build_started = time.perf_counter()

            create_daily_time_series(con, config)

            con.execute("COMMIT")

        except Exception:
            con.execute("ROLLBACK")
            raise

        print(
            f"Build elapsed: "
            f"{time.perf_counter() - build_started:.2f} s"
        )

        report(con, "1. DAILY TIME SERIES SUMMARY", """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT sku) AS unique_sku,
                COUNT(DISTINCT warehouse_id) AS warehouses,
                COUNT(DISTINCT date) AS calendar_days,
                MIN(date) AS first_date,
                MAX(date) AS last_date
            FROM daily_time_series
        """)

        report(con, "2. SALES SUMMARY", """
            SELECT
                SUM(sales) AS total_sales,
                COUNT(*) FILTER (
                    WHERE sales > 0
                ) AS positive_sales_days,
                COUNT(*) FILTER (
                    WHERE sales = 0
                ) AS zero_sales_days,
                COUNT(*) FILTER (
                    WHERE sales < 0
                ) AS negative_sales_days,
                COUNT(*) FILTER (
                    WHERE sales IS NULL
                ) AS missing_sales_days
            FROM daily_time_series
        """)

        report(con, "3. STOCK SUMMARY", """
            SELECT
                COUNT(*) FILTER (
                    WHERE stock_known
                ) AS known_stock_days,
                COUNT(*) FILTER (
                    WHERE NOT stock_known
                ) AS unknown_stock_days,
                COUNT(*) FILTER (
                    WHERE free_stock > 0
                ) AS positive_stock_days,
                COUNT(*) FILTER (
                    WHERE free_stock = 0
                ) AS zero_stock_days,
                COUNT(*) FILTER (
                    WHERE free_stock < 0
                ) AS negative_stock_days
            FROM daily_time_series
        """)

        report(con, "4. SKU STOCK COVERAGE", """
            WITH coverage AS (
                SELECT
                    sku,
                    COUNT(*) AS total_days,
                    COUNT(*) FILTER (
                        WHERE stock_known
                    ) AS known_days
                FROM daily_time_series
                GROUP BY sku
            )
            SELECT
                COUNT(*) FILTER (
                    WHERE known_days = total_days
                ) AS full_stock_history,
                COUNT(*) FILTER (
                    WHERE known_days > 0
                      AND known_days < total_days
                ) AS partial_stock_history,
                COUNT(*) FILTER (
                    WHERE known_days = 0
                ) AS no_stock_history
            FROM coverage
        """)

        con.execute("CHECKPOINT")

    size_mb = database.stat().st_size / 1024**2

    print(f"\nDatabase size: {size_mb:.2f} MiB")
    print(f"Total elapsed: {time.perf_counter() - started:.2f} s")
    print("Daily time series created successfully.")


if __name__ == "__main__":
    run()
