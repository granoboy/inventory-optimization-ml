import time

import duckdb
import pandas as pd

from .data_loader import ROOT, load_config
from .data_validation import report
from .time_series import get_classification_bounds


def create_demand_statistics(con, config):
    """SKU-level historical snapshot; not used to classify individual days."""
    calculation_date = pd.Timestamp(
        config["experiment"]["calculation_date"]
    ).normalize()

    history_end = pd.Timestamp(
        config["experiment"]["history_end_date"]
    ).normalize()

    average_sales_months = int(
        config["demand"]["average_sales_period_months"]
    )

    average_start = (
        calculation_date
        - pd.DateOffset(months=average_sales_months)
    ).date().isoformat()

    average_end = history_end.date().isoformat()

    con.execute(f"""
        CREATE OR REPLACE TABLE sku_demand_statistics AS

        SELECT
            sku,
            warehouse_id,

            COUNT(*) FILTER (
                WHERE free_stock > 0
            ) AS positive_stock_days,

            COALESCE(
                SUM(sales) FILTER (
                    WHERE free_stock > 0
                ),
                0
            ) AS sales_with_positive_stock,

            AVG(sales) FILTER (
                WHERE free_stock > 0
            ) AS avg_daily_sales_for_shortage

        FROM daily_time_series

        WHERE date BETWEEN
            DATE '{average_start}'
            AND DATE '{average_end}'

        GROUP BY
            sku,
            warehouse_id
    """)


def create_demand_time_series(con, config):
    coefficient = float(
        config["demand"]["shortage_coefficient"]
    )

    if coefficient < 0:
        raise ValueError(
            "Shortage coefficient must be non-negative."
        )

    classification_start, history_end = get_classification_bounds(config)
    average_months = int(config["demand"]["average_sales_period_months"])
    if average_months <= 0:
        raise ValueError("Average sales period must be positive.")

    # Calculate the rolling average BEFORE restricting the output dates.
    # The current day is excluded; the preceding calendar year is included.
    con.execute(f"""
        CREATE OR REPLACE TABLE demand_time_series AS

        WITH rolling AS (
            SELECT *,
                AVG(sales) FILTER (WHERE free_stock > 0) OVER (
                    PARTITION BY sku, warehouse_id
                    ORDER BY date
                    RANGE BETWEEN INTERVAL '{average_months} months' PRECEDING
                          AND INTERVAL '1 day' PRECEDING
                ) AS avg_daily_sales_for_shortage
            FROM daily_time_series
            WHERE date <= DATE '{history_end.isoformat()}'
        )

        SELECT
            t.sku,
            t.warehouse_id,
            t.date,
            t.sales,
            t.free_stock,
            t.stock_known,
            t.avg_daily_sales_for_shortage,

            CASE
                WHEN NOT t.stock_known THEN NULL

                ELSE (
                    (
                        t.sales = 0
                        AND t.free_stock <
                            t.avg_daily_sales_for_shortage * ?
                    )
                    OR
                    (
                        t.free_stock = 0
                        AND t.sales <
                            t.avg_daily_sales_for_shortage
                    )
                    OR
                    (
                        t.free_stock = 0
                        AND t.sales = 0
                    )
                )
            END AS is_shortage

        FROM rolling t
        WHERE t.date >= DATE '{classification_start.isoformat()}'

        ORDER BY
            t.sku,
            t.date
    """, [coefficient])



def create_analysis_statistics(con, config):
    calculation_date = pd.Timestamp(
        config["experiment"]["calculation_date"]
    ).date().isoformat()

    history_end = pd.Timestamp(
        config["experiment"]["history_end_date"]
    ).date().isoformat()

    con.execute(f"""
        CREATE OR REPLACE TABLE sku_analysis_statistics AS

        WITH periods AS (
            SELECT
                sku,
                warehouse_id,

                CAST(
                    DATE '{calculation_date}'
                    - analysis_months * INTERVAL '30 days'
                    AS DATE
                ) AS analysis_start,

                DATE '{history_end}' AS analysis_end,

                CAST(shortage_threshold_pct AS DOUBLE)
                    AS shortage_threshold_pct,

                LOWER(TRIM(CAST(restore_demand AS VARCHAR)))
                    IN ('да', 'true', '1', 'yes')
                    AS restore_demand_enabled

            FROM working_sku
        ),

        counts AS (
            SELECT
                p.sku,
                p.warehouse_id,
                p.analysis_start,
                p.analysis_end,
                p.shortage_threshold_pct,
                p.restore_demand_enabled,

                DATE_DIFF(
                    'day',
                    p.analysis_start,
                    p.analysis_end
                ) + 1 AS analysis_days,

                COUNT(*) FILTER (
                    WHERE t.date >= p.analysis_start
                    AND t.is_shortage IS TRUE
                ) AS shortage_days,

                COUNT(*) FILTER (
                    WHERE t.date >= p.analysis_start
                    AND t.is_shortage IS FALSE
                ) AS non_shortage_days,

                COUNT(*) FILTER (
                    WHERE t.date < p.analysis_start
                    AND t.is_shortage IS FALSE
                ) AS available_previous_days

            FROM periods p

            LEFT JOIN demand_time_series t
                ON p.sku = t.sku
                AND p.warehouse_id = t.warehouse_id
                AND t.date <= p.analysis_end

            GROUP BY
                p.sku,
                p.warehouse_id,
                p.analysis_start,
                p.analysis_end,
                p.shortage_threshold_pct,
                p.restore_demand_enabled
        ),

        completeness AS (
            SELECT
                *,
                analysis_days
                    - shortage_days
                    - non_shortage_days
                    AS unknown_days

            FROM counts
        ),

        shares AS (
            SELECT
                *,

                CASE
                    WHEN unknown_days = 0
                    THEN 100.0 * shortage_days
                        / NULLIF(analysis_days, 0)
                    ELSE NULL
                END AS shortage_pct

            FROM completeness
        ),

        decisions AS (
            SELECT
                *,

                CASE
                    WHEN unknown_days > 0
                        THEN 'unknown_days'

                    WHEN shortage_days = 0
                        THEN 'no_shortage'

                    WHEN NOT restore_demand_enabled
                        THEN 'disabled_by_setting'

                    WHEN shortage_days * 100.0
                        >= shortage_threshold_pct * analysis_days
                        THEN 'disabled_by_threshold'

                    WHEN available_previous_days < shortage_days
                        THEN 'insufficient_history'

                    ELSE 'restored'

                END AS restoration_status

            FROM shares
        )

        SELECT
            sku,
            warehouse_id,
            analysis_start,
            analysis_end,
            analysis_days,
            shortage_days,
            non_shortage_days,
            unknown_days,
            shortage_pct,
            shortage_threshold_pct,
            restore_demand_enabled,
            available_previous_days,
            restoration_status,

            restoration_status NOT IN (
                'unknown_days',
                'insufficient_history'
            ) AS is_eligible

        FROM decisions
    """)


def create_restored_demand_series(con):
    con.execute("""
        CREATE OR REPLACE TABLE restored_demand_series AS

        WITH current_period AS (
            SELECT
                t.sku,
                t.warehouse_id,
                t.date AS source_date,
                t.sales,
                t.is_shortage,
                FALSE AS is_historical_extension

            FROM demand_time_series t

            INNER JOIN sku_analysis_statistics s
                USING (sku, warehouse_id)

            WHERE s.is_eligible

                AND t.date BETWEEN
                    s.analysis_start AND s.analysis_end

                AND (
                    s.restoration_status <> 'restored'
                    OR t.is_shortage IS FALSE
                )
        ),

        previous_period AS (
            SELECT
                t.sku,
                t.warehouse_id,
                t.date AS source_date,
                t.sales,
                t.is_shortage,
                TRUE AS is_historical_extension,

                s.shortage_days,

                ROW_NUMBER() OVER (
                    PARTITION BY
                        t.sku,
                        t.warehouse_id
                    ORDER BY t.date DESC
                ) AS previous_rank

            FROM demand_time_series t

            INNER JOIN sku_analysis_statistics s
                USING (sku, warehouse_id)

            WHERE s.restoration_status = 'restored'
                AND t.date < s.analysis_start
                AND t.is_shortage IS FALSE
        ),

        combined AS (
            SELECT
                sku,
                warehouse_id,
                source_date,
                sales,
                is_shortage,
                is_historical_extension

            FROM current_period

            UNION ALL

            SELECT
                sku,
                warehouse_id,
                source_date,
                sales,
                is_shortage,
                is_historical_extension

            FROM previous_period

            WHERE previous_rank <= shortage_days
        )

        SELECT
            sku,
            warehouse_id,

            ROW_NUMBER() OVER (
                PARTITION BY sku, warehouse_id
                ORDER BY source_date
            ) AS series_index,

            source_date,
            sales,
            is_shortage,
            is_historical_extension

        FROM combined

        ORDER BY
            sku,
            warehouse_id,
            series_index
    """)


def run():
    config = load_config()

    database = ROOT / config["paths"]["database"]

    started = time.perf_counter()

    with duckdb.connect(str(database)) as con:

        print(
            "\nCreating SKU demand statistics (snapshot)...",
            flush=True
        )

        con.execute("BEGIN TRANSACTION")

        try:
            create_demand_statistics(con, config)

            print(
                "Classifying shortage days using rolling averages...",
                flush=True
            )

            create_demand_time_series(con, config)

            print(
                "Analyzing individual SKU periods...",
                flush=True
            )

            create_analysis_statistics(con, config)

            print(
                "Restoring demand time series...",
                flush=True
            )

            create_restored_demand_series(con)

            con.execute("COMMIT")

        except Exception:
            con.execute("ROLLBACK")
            raise

        report(con, "1. DEMAND STATISTICS SUMMARY", """
            SELECT
                COUNT(*) AS total_sku,

                COUNT(*) FILTER (
                    WHERE positive_stock_days > 0
                ) AS sku_with_positive_stock,

                COUNT(*) FILTER (
                    WHERE positive_stock_days = 0
                ) AS sku_without_positive_stock,

                COUNT(*) FILTER (
                    WHERE avg_daily_sales_for_shortage IS NULL
                ) AS unknown_average,

                COUNT(*) FILTER (
                    WHERE avg_daily_sales_for_shortage = 0
                ) AS zero_average,

                ROUND(
                    AVG(avg_daily_sales_for_shortage),
                    4
                ) AS mean_of_sku_averages,

                ROUND(
                    MEDIAN(avg_daily_sales_for_shortage),
                    4
                ) AS median_of_sku_averages,

                ROUND(
                    MAX(avg_daily_sales_for_shortage),
                    4
                ) AS max_sku_average

            FROM sku_demand_statistics
        """)

        report(con, "2. DEMAND TIME SERIES SUMMARY", """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT sku) AS unique_sku,
                MIN(date) AS first_date,
                MAX(date) AS last_date,
                SUM(sales) AS total_sales,
                COUNT(*) FILTER (
                    WHERE avg_daily_sales_for_shortage IS NULL
                ) AS unknown_rolling_average_days

            FROM demand_time_series
        """)

        report(con, "3. SHORTAGE CLASSIFICATION", """
            SELECT
                CASE
                    WHEN is_shortage IS TRUE
                        THEN 'SHORTAGE'
                    WHEN is_shortage IS FALSE
                        THEN 'NON_SHORTAGE'
                    ELSE 'UNKNOWN'
                END AS day_status,

                COUNT(*) AS total_days,

                ROUND(
                    100.0 * COUNT(*) /
                    SUM(COUNT(*)) OVER (),
                    4
                ) AS share_pct,

                COUNT(*) FILTER (
                    WHERE sales > 0
                ) AS days_with_sales,

                SUM(sales) AS total_sales

            FROM demand_time_series

            GROUP BY day_status
            ORDER BY day_status
        """)

        report(con, "4. SHORTAGE BY STOCK STATUS", """
            SELECT
                CASE
                    WHEN NOT stock_known THEN 'UNKNOWN'
                    WHEN free_stock = 0 THEN 'ZERO'
                    ELSE 'POSITIVE'
                END AS stock_status,

                COUNT(*) AS total_days,

                COUNT(*) FILTER (
                    WHERE is_shortage IS TRUE
                ) AS shortage_days,

                COUNT(*) FILTER (
                    WHERE is_shortage IS FALSE
                ) AS non_shortage_days,

                COUNT(*) FILTER (
                    WHERE is_shortage IS NULL
                ) AS unclassified_days

            FROM demand_time_series

            GROUP BY stock_status
            ORDER BY stock_status
        """)


        report(con, "5. RESTORATION STATUS", """
            SELECT
                restoration_status,
                COUNT(*) AS sku_count,
                SUM(analysis_days) AS analysis_days,
                SUM(shortage_days) AS shortage_days,
                SUM(unknown_days) AS unknown_days
            FROM sku_analysis_statistics
            GROUP BY restoration_status
            ORDER BY restoration_status
        """)

        report(con, "6. ELIGIBILITY SUMMARY", """
            SELECT
                COUNT(*) AS total_sku,

                COUNT(*) FILTER (
                    WHERE is_eligible
                ) AS eligible_sku,

                COUNT(*) FILTER (
                    WHERE NOT is_eligible
                ) AS excluded_sku,

                SUM(analysis_days) FILTER (
                    WHERE is_eligible
                ) AS expected_series_rows

            FROM sku_analysis_statistics
        """)

        report(con, "7. RESTORED SERIES SUMMARY", """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT sku) AS unique_sku,
                MIN(source_date) AS first_source_date,
                MAX(source_date) AS last_source_date,

                COUNT(*) FILTER (
                    WHERE is_historical_extension
                ) AS historical_extension_days,

                COUNT(*) FILTER (
                    WHERE is_shortage IS TRUE
                ) AS remaining_shortage_days,

                COUNT(*) FILTER (
                    WHERE is_shortage IS NULL
                ) AS unknown_days,

                SUM(sales) AS total_sales

            FROM restored_demand_series
        """)

        report(con, "8. RESTORATION BY ANALYSIS PERIOD", """
            SELECT
                p.analysis_months,

                COUNT(*) AS total_sku,

                COUNT(*) FILTER (
                    WHERE s.is_eligible
                ) AS eligible_sku,

                COUNT(*) FILTER (
                    WHERE s.restoration_status = 'restored'
                ) AS restored_sku,

                COUNT(*) FILTER (
                    WHERE NOT s.is_eligible
                ) AS excluded_sku

            FROM sku_analysis_statistics s

            INNER JOIN working_sku p
                USING (sku, warehouse_id)

            GROUP BY p.analysis_months
            ORDER BY p.analysis_months
        """)

        con.execute("CHECKPOINT")

    size_mb = database.stat().st_size / 1024**2

    print(f"\nDatabase size: {size_mb:.2f} MiB")

    print(
        f"Total elapsed: "
        f"{time.perf_counter() - started:.2f} s"
    )

    print("Demand restoration completed.")


if __name__ == "__main__":
    run()
