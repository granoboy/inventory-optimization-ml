from datetime import date

import duckdb
import pytest

from src.time_series import (
    get_history_bounds,
    get_classification_bounds,
    create_daily_time_series,
)


@pytest.fixture
def config():
    return {
        "experiment": {
            "calculation_date": "2026-12-04",
            "history_end_date": "2026-12-03"
        },
        "warehouse": {
            "main_id": 1,
            "child_ids": [2, 3]
        },
        "selection": {
            "allowed_analysis_months": [1]
        },
        "demand": {
            "average_sales_period_months": 3
        }
    }


@pytest.fixture
def prepared_database(config):
    with duckdb.connect(":memory:") as con:

        con.execute("""
            CREATE TABLE working_sku (
                sku VARCHAR
            )
        """)

        con.execute("""
            INSERT INTO working_sku VALUES
                ('SKU_A'),
                ('SKU_B'),
                ('SKU_C')
        """)

        con.execute("""
            CREATE TABLE working_history (
                sku VARCHAR,
                warehouse_id INTEGER,
                date DATE,
                sales BIGINT,
                free_stock BIGINT,
                is_main BOOLEAN
            )
        """)

        con.execute("""
            INSERT INTO working_history VALUES
                ('SKU_A', 1, '2026-06-01', 2, 25, TRUE),
                ('SKU_A', 1, '2026-09-01', 2, 20, TRUE),
                ('SKU_A', 1, '2026-09-03', 1, 17, TRUE),
                ('SKU_A', 1, '2026-09-05', 3, 14, TRUE),
                ('SKU_A', 2, '2026-09-05', 2, 50, FALSE),
                ('SKU_A', 3, '2026-09-05', 1, 60, FALSE),
                ('SKU_A', 1, '2026-09-07', 14, 0, TRUE),
                ('SKU_A', 2, '2026-09-08', 4, 40, FALSE),
                ('SKU_A', 1, '2026-09-09', 0, 20, TRUE),
                ('SKU_A', 1, '2026-12-04', 100, 200, TRUE),

                ('SKU_B', 2, '2026-09-04', 2, 30, FALSE),
                ('SKU_B', 1, '2026-09-06', 1, 10, TRUE),

                ('SKU_C', 2, '2026-09-05', 5, 25, FALSE)
        """)

        create_daily_time_series(con, config)

        yield con


def get_day(con, sku, day):
    return con.execute("""
        SELECT sales, free_stock, stock_known
        FROM daily_time_series
        WHERE sku = ?
          AND date = CAST(? AS DATE)
    """, [sku, day]).fetchall()


def test_history_bounds(config):
    start, end = get_history_bounds(config)

    assert start == date(2026, 6, 4)
    assert get_classification_bounds(config)[0] == date(2026, 9, 4)
    assert end == date(2026, 12, 3)


def test_history_depth(config):
    config["selection"]["allowed_analysis_months"] = [1, 4]

    start, end = get_history_bounds(config)

    assert start == date(2025, 9, 4)
    assert get_classification_bounds(config)[0] == date(2025, 12, 4)
    assert end == date(2026, 12, 3)


def test_invalid_history_end(config):
    config["experiment"]["history_end_date"] = "2026-12-04"

    with pytest.raises(ValueError):
        get_history_bounds(config)


def test_calendar_size(prepared_database):
    rows = prepared_database.execute("""
        SELECT
            COUNT(*),
            COUNT(DISTINCT sku),
            COUNT(DISTINCT date)
        FROM daily_time_series
    """).fetchall()

    assert rows == [(549, 3, 183)]


def test_unique_keys(prepared_database):
    rows = prepared_database.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT sku, warehouse_id, date
            FROM daily_time_series
            GROUP BY sku, warehouse_id, date
            HAVING COUNT(*) > 1
        )
    """).fetchall()

    assert rows == [(0,)]


def test_sales_aggregation(prepared_database):
    assert get_day(
        prepared_database, "SKU_A", "2026-09-05"
    ) == [(6, 14, True)]


def test_missing_sales_filled_with_zero(prepared_database):
    assert get_day(
        prepared_database, "SKU_A", "2026-09-06"
    ) == [(0, 14, True)]


def test_initial_stock(prepared_database):
    assert get_day(
        prepared_database, "SKU_A", "2026-06-04"
    ) == [(0, 25, True)]


def test_stock_forward_fill(prepared_database):
    assert get_day(
        prepared_database, "SKU_A", "2026-09-06"
    ) == [(0, 14, True)]


def test_zero_stock_preserved(prepared_database):
    assert get_day(
        prepared_database, "SKU_A", "2026-09-07"
    ) == [(14, 0, True)]

    assert get_day(
        prepared_database, "SKU_A", "2026-09-08"
    ) == [(4, 0, True)]


def test_stock_replenishment(prepared_database):
    assert get_day(
        prepared_database, "SKU_A", "2026-09-09"
    ) == [(0, 20, True)]

    assert get_day(
        prepared_database, "SKU_A", "2026-09-10"
    ) == [(0, 20, True)]


def test_unknown_initial_stock(prepared_database):
    assert get_day(
        prepared_database, "SKU_B", "2026-09-04"
    ) == [(2, None, False)]

    assert get_day(
        prepared_database, "SKU_B", "2026-09-05"
    ) == [(0, None, False)]


def test_first_known_stock(prepared_database):
    assert get_day(
        prepared_database, "SKU_B", "2026-09-06"
    ) == [(1, 10, True)]

    assert get_day(
        prepared_database, "SKU_B", "2026-09-07"
    ) == [(0, 10, True)]


def test_child_stock_not_used(prepared_database):
    assert get_day(
        prepared_database, "SKU_C", "2026-09-05"
    ) == [(5, None, False)]

    rows = prepared_database.execute("""
        SELECT COUNT(*)
        FROM daily_time_series
        WHERE sku = 'SKU_C'
          AND stock_known
    """).fetchall()

    assert rows == [(0,)]


def test_future_records_excluded(prepared_database):
    rows = prepared_database.execute("""
        SELECT MAX(date), MAX(free_stock)
        FROM daily_time_series
    """).fetchall()

    assert rows == [(date(2026, 12, 3), 25)]


def test_total_sales_conservation(prepared_database):
    rows = prepared_database.execute("""
        SELECT SUM(sales)
        FROM daily_time_series
    """).fetchall()

    assert rows == [(35,)]


def test_main_warehouse_id(prepared_database):
    rows = prepared_database.execute("""
        SELECT DISTINCT warehouse_id
        FROM daily_time_series
    """).fetchall()

    assert rows == [(1,)]


def test_repeatable_creation(prepared_database, config):
    con = prepared_database

    before = con.execute("""
        SELECT *
        FROM daily_time_series
        ORDER BY sku, date
    """).fetchall()

    create_daily_time_series(con, config)

    after = con.execute("""
        SELECT *
        FROM daily_time_series
        ORDER BY sku, date
    """).fetchall()

    assert before == after



def test_rolling_uses_warmup_without_classifying_it(prepared_database, config):
    from src.demand_preprocessing import create_demand_time_series

    config["demand"]["shortage_coefficient"] = 1.0
    create_demand_time_series(prepared_database, config)
    result = prepared_database.execute("""
        SELECT MIN(date), MAX(date), COUNT(*)
        FROM demand_time_series
    """).fetchone()
    assert result == (date(2026, 9, 4), date(2026, 12, 3), 273)
    average = prepared_database.execute("""
        SELECT avg_daily_sales_for_shortage
        FROM demand_time_series
        WHERE sku = 'SKU_A' AND date = DATE '2026-09-04'
    """).fetchone()[0]
    assert average == pytest.approx(3 / 92)


def test_two_year_history_for_production_parameters(config):
    config["demand"]["average_sales_period_months"] = 12
    config["selection"]["allowed_analysis_months"] = [1, 2, 3, 4]
    assert get_history_bounds(config) == (date(2024, 12, 4), date(2026, 12, 3))
    assert get_classification_bounds(config) == (date(2025, 12, 4), date(2026, 12, 3))
