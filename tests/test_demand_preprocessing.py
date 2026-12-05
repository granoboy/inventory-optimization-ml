from datetime import date

import duckdb
import pytest

from src.demand_preprocessing import (
    create_demand_statistics,
    create_demand_time_series,
)


@pytest.fixture
def config():
    return {
        "experiment": {
            "calculation_date": "2026-12-04",
            "history_end_date": "2026-12-03",
        },
        "selection": {"allowed_analysis_months": [1, 2, 3, 4]},
        "demand": {
            "average_sales_period_months": 12,
            "shortage_coefficient": 1.0,
        },
    }


@pytest.fixture
def con(config):
    connection = duckdb.connect(":memory:")

    connection.execute("""
        CREATE TABLE daily_time_series (
            sku VARCHAR,
            warehouse_id INTEGER,
            date DATE,
            sales BIGINT,
            free_stock BIGINT,
            stock_known BOOLEAN
        )
    """)

    rows = [
        # SKU_A: average = (12 + 0 + 0 + 0) / 4 = 3
        ("SKU_A", 1, "2026-11-01", 12, 20, True),
        ("SKU_A", 1, "2026-11-02", 0, 2, True),
        ("SKU_A", 1, "2026-11-03", 0, 6, True),
        ("SKU_A", 1, "2026-11-04", 0, 5, True),
        ("SKU_A", 1, "2026-11-05", 2, 0, True),
        ("SKU_A", 1, "2026-11-06", 3, 0, True),
        ("SKU_A", 1, "2026-11-07", 5, 0, True),
        ("SKU_A", 1, "2026-11-08", 0, 0, True),
        ("SKU_A", 1, "2026-11-09", 0, None, False),
        ("SKU_A", 1, "2026-11-10", 2, None, False),

        # SKU_B: average = 0
        ("SKU_B", 1, "2026-11-01", 0, 5, True),
        ("SKU_B", 1, "2026-11-02", 0, 0, True),
        ("SKU_B", 1, "2026-11-03", 2, 0, True),

        # SKU_C: average = NULL
        ("SKU_C", 1, "2026-11-01", 0, 0, True),
        ("SKU_C", 1, "2026-11-02", 3, 0, True),

        # SKU_D: unknown stock
        ("SKU_D", 1, "2026-11-01", 0, None, False),
        ("SKU_D", 1, "2026-11-02", 5, None, False),

        # SKU_E: average = (1 + 0) / 2 = 0.5
        ("SKU_E", 1, "2026-11-01", 1, 5, True),
        ("SKU_E", 1, "2026-11-02", 0, 1, True),
        ("SKU_E", 1, "2026-11-03", 0, 0, True),
    ]

    connection.executemany("""
        INSERT INTO daily_time_series
        VALUES (?, ?, ?, ?, ?, ?)
    """, rows)

    create_demand_statistics(connection, config)
    create_demand_time_series(connection, config)

    yield connection

    connection.close()


def get_average(con, sku):
    return con.execute("""
        SELECT avg_daily_sales_for_shortage
        FROM sku_demand_statistics
        WHERE sku = ?
    """, [sku]).fetchall()[0][0]


def get_shortage(con, sku, date):
    return con.execute("""
        SELECT is_shortage
        FROM demand_time_series
        WHERE sku = ?
            AND date = CAST(? AS DATE)
    """, [sku, date]).fetchall()[0][0]


def test_statistics_coverage(con):
    result = con.execute("""
        SELECT COUNT(*), COUNT(DISTINCT sku)
        FROM sku_demand_statistics
    """).fetchall()[0]

    assert result == (5, 5)


def test_average_regular_demand(con):
    assert get_average(con, "SKU_A") == pytest.approx(3.0)


def test_positive_stock_statistics(con):
    result = con.execute("""
        SELECT
            positive_stock_days,
            sales_with_positive_stock
        FROM sku_demand_statistics
        WHERE sku = 'SKU_A'
    """).fetchall()[0]

    assert result == (4, 12)


def test_zero_average(con):
    assert get_average(con, "SKU_B") == 0


def test_unknown_average_zero_stock(con):
    assert get_average(con, "SKU_C") is None


def test_unknown_average_unknown_stock(con):
    assert get_average(con, "SKU_D") is None


def test_intermittent_demand_average(con):
    assert get_average(con, "SKU_E") == pytest.approx(0.5)


def test_condition_one(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-02"
    ) is True


def test_condition_one_equal_boundary(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-03"
    ) is False


def test_condition_one_above_boundary(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-04"
    ) is False


def test_condition_two(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-05"
    ) is True


def test_condition_two_equal_boundary(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-06"
    ) is False


def test_condition_two_above_boundary(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-07"
    ) is False


def test_condition_three(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-08"
    ) is True


def test_positive_stock_and_sales(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-01"
    ) is False


def test_unknown_stock_without_sales(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-09"
    ) is None


def test_unknown_stock_with_sales(con):
    assert get_shortage(
        con, "SKU_A", "2026-11-10"
    ) is None


def test_missing_prior_average_positive_stock(con):
    assert get_shortage(
        con, "SKU_B", "2026-11-01"
    ) is None


def test_zero_average_zero_stock_zero_sales(con):
    assert get_shortage(
        con, "SKU_B", "2026-11-02"
    ) is True


def test_zero_average_zero_stock_positive_sales(con):
    assert get_shortage(
        con, "SKU_B", "2026-11-03"
    ) is False


def test_unknown_average_zero_stock_zero_sales(con):
    assert get_shortage(
        con, "SKU_C", "2026-11-01"
    ) is True


def test_unknown_average_zero_stock_positive_sales(con):
    assert get_shortage(
        con, "SKU_C", "2026-11-02"
    ) is None


def test_equal_average_positive_stock(con):
    assert get_shortage(
        con, "SKU_E", "2026-11-02"
    ) is False


def test_shortage_coefficient(con, config):
    config["demand"]["shortage_coefficient"] = 2.0

    create_demand_time_series(con, config)

    # Stock 5 < rolling average 4 * coefficient 2
    assert get_shortage(
        con, "SKU_A", "2026-11-04"
    ) is True

    # Condition two is independent of coefficient
    assert get_shortage(
        con, "SKU_A", "2026-11-06"
    ) is False


def test_negative_coefficient_rejected(con, config):
    config["demand"]["shortage_coefficient"] = -1.0

    with pytest.raises(ValueError):
        create_demand_time_series(con, config)


def test_average_period_boundaries(con, config):
    con.execute("""
        INSERT INTO daily_time_series VALUES
            ('SKU_A', 1, '2025-12-03', 1000, 20, TRUE),
            ('SKU_A', 1, '2025-12-04', 3, 20, TRUE),
            ('SKU_A', 1, '2026-12-03', 3, 20, TRUE),
            ('SKU_A', 1, '2026-12-04', 1000, 20, TRUE)
    """)

    create_demand_statistics(con, config)

    result = con.execute("""
        SELECT
            positive_stock_days,
            sales_with_positive_stock,
            avg_daily_sales_for_shortage
        FROM sku_demand_statistics
        WHERE sku = 'SKU_A'
    """).fetchall()[0]

    assert result == (6, 18, 3.0)


def test_source_data_preserved(con):
    source = con.execute("""
        SELECT *
        FROM daily_time_series
        ORDER BY sku, warehouse_id, date
    """).fetchall()

    processed = con.execute("""
        SELECT
            sku,
            warehouse_id,
            date,
            sales,
            free_stock,
            stock_known
        FROM demand_time_series
        ORDER BY sku, warehouse_id, date
    """).fetchall()

    assert source == processed
    assert len(source) == 20


def test_unique_daily_keys(con):
    result = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT sku, warehouse_id, date
            FROM demand_time_series
            GROUP BY sku, warehouse_id, date
            HAVING COUNT(*) > 1
        )
    """).fetchall()[0][0]

    assert result == 0


def test_repeatable_processing(con, config):
    before = con.execute("""
        SELECT *
        FROM demand_time_series
        ORDER BY sku, warehouse_id, date
    """).fetchall()

    create_demand_statistics(con, config)
    create_demand_time_series(con, config)

    after = con.execute("""
        SELECT *
        FROM demand_time_series
        ORDER BY sku, warehouse_id, date
    """).fetchall()

    assert before == after



def get_day_average(con, sku, day):
    return con.execute("""
        SELECT avg_daily_sales_for_shortage
        FROM demand_time_series
        WHERE sku = ? AND date = CAST(? AS DATE)
    """, [sku, day]).fetchone()[0]


@pytest.mark.parametrize("day, expected", [
    ("2026-11-01", None),
    ("2026-11-02", 12.0),
    ("2026-11-03", 6.0),
    ("2026-11-04", 4.0),
    ("2026-11-05", 3.0),
    ("2026-11-08", 3.0),
])
def test_rolling_average_changes_by_day(con, day, expected):
    assert get_day_average(con, "SKU_A", day) == expected


def test_rolling_calendar_boundaries_and_no_future_data(con, config):
    con.execute("""
        INSERT INTO daily_time_series VALUES
            ('SKU_R', 1, '2024-12-03', 999, 20, TRUE),
            ('SKU_R', 1, '2024-12-04', 10, 20, TRUE),
            ('SKU_R', 1, '2025-12-03', 2, 20, TRUE),
            ('SKU_R', 1, '2025-12-04', 0, 5, TRUE),
            ('SKU_R', 1, '2025-12-05', 100, 0, TRUE),
            ('SKU_R', 1, '2025-12-06', 0, 1, TRUE),
            ('SKU_R', 1, '2026-12-04', 999, 20, TRUE)
    """)
    create_demand_time_series(con, config)
    assert get_day_average(con, "SKU_R", "2025-12-04") == 6.0
    assert get_shortage(con, "SKU_R", "2025-12-04") is True
    assert get_day_average(con, "SKU_R", "2025-12-05") == 1.0
    assert get_day_average(con, "SKU_R", "2025-12-06") == 1.0
    assert con.execute("""
        SELECT MIN(date), MAX(date), COUNT(*) FROM demand_time_series
        WHERE sku = 'SKU_R'
    """).fetchone() == (
        date(2025, 12, 4),
        date(2025, 12, 6), 3
    )


def test_fractional_rolling_average(con):
    assert get_day_average(con, "SKU_E", "2026-11-03") == 0.5
