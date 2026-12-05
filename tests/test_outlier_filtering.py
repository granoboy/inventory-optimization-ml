from datetime import date, timedelta
import math

import duckdb
import pytest

from src.outlier_filtering import (
    create_outlier_statistics,
    create_filtered_demand_series,
)


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    connection.execute("""
        CREATE TABLE restored_demand_series (
            sku VARCHAR, warehouse_id INTEGER, series_index BIGINT,
            source_date DATE, sales BIGINT, is_shortage BOOLEAN,
            is_historical_extension BOOLEAN
        );
        CREATE TABLE working_sku (
            sku VARCHAR, warehouse_id INTEGER, outlier_filter_pct DOUBLE
        )
    """)
    yield connection
    connection.close()


def insert(con, values, pct=2, sku="A", warehouse=1):
    con.execute("INSERT INTO working_sku VALUES (?, ?, ?)", [sku, warehouse, pct])
    rows = [
        (sku, warehouse, i, date(2026, 1, 1) + timedelta(days=i * 2),
         sales, False, i == 1)
        for i, sales in enumerate(values, 1)
    ]
    con.executemany("INSERT INTO restored_demand_series VALUES (?, ?, ?, ?, ?, ?, ?)", rows)


def rebuild(con, ignore_zeros=True):
    create_outlier_statistics(con, {"demand": {
        "ignore_zero_sales_for_outliers": ignore_zeros,
    }})
    create_filtered_demand_series(con)


def values(con, sku="A", warehouse=1):
    return [r[0] for r in con.execute("""
        SELECT filtered_sales FROM filtered_demand_series
        WHERE sku = ? AND warehouse_id = ? ORDER BY series_index
    """, [sku, warehouse]).fetchall()]


def stats(con, sku="A", warehouse=1):
    return con.execute("""
        SELECT positive_days, filter_base_days, requested_filter_days,
            actual_filtered_days, cap_sales, sales_before, sales_after,
            removed_sales, outlier_status
        FROM sku_outlier_statistics WHERE sku = ? AND warehouse_id = ?
    """, [sku, warehouse]).fetchone()


@pytest.mark.parametrize("sales,pct,expected", [
    ([14, 7, 67, 15, 5, 150, 48, 50, 38, 102], 10,
     [14, 7, 67, 15, 5, 102, 48, 50, 38, 102]),
    ([14, 7, 67, 15, 5, 150, 48, 50, 38, 102], 20,
     [14, 7, 67, 15, 5, 67, 48, 50, 38, 67]),
    ([0, 3, 0, 2, 9, 0], 2, [0, 3, 0, 2, 3, 0]),
    ([1, 5, 5], 2, [1, 5, 5]),
    ([0, 0, 10, 0, 20, 0], 20, [0, 0, 10, 0, 20, 0]),
    ([0, 0, 0], 2, [0, 0, 0]),
    ([1, 2, 99], 0, [1, 2, 99]),
])
def test_examples(con, sales, pct, expected):
    insert(con, sales, pct)
    rebuild(con)
    assert values(con) == expected


@pytest.mark.parametrize("positive_count,expected_k", [(3, 1), (50, 1), (51, 2), (100, 2), (101, 3)])
def test_ceil_and_positive_day_base(con, positive_count, expected_k):
    insert(con, [0, 0] + list(range(1, positive_count + 1)) + [0] * 5)
    rebuild(con)
    s = stats(con)
    assert s[:5] == (positive_count, positive_count, expected_k,
                     expected_k, positive_count - expected_k)


@pytest.mark.parametrize("ignore_zeros,base,k,cap", [(True, 10, 1, 9), (False, 60, 2, 8)])
def test_zero_setting_and_initial_zero_exclusion(con, ignore_zeros, base, k, cap):
    insert(con, [0] * 20 + list(range(1, 11)) + [0] * 50)
    rebuild(con, ignore_zeros)
    assert stats(con)[:5] == (10, base, k, k, cap)


def test_minimum_cap_is_observed_positive_value(con):
    insert(con, [3, 9, 20] + [0] * 97, 20)
    rebuild(con, False)
    assert stats(con)[:5] == (3, 100, 20, 2, 3)
    assert values(con)[:3] == [3, 3, 3]


def test_ties_are_not_counted_as_changed(con):
    insert(con, [1, 10, 10, 10], 20)
    rebuild(con)
    assert stats(con)[2:5] == (1, 0, 10)
    assert stats(con)[-1] == "no_change"


@pytest.mark.parametrize("pct", [-1, 21, None, math.nan, math.inf])
def test_invalid_parameter_rejected(con, pct):
    insert(con, [1, 2, 3], pct)
    with pytest.raises(ValueError):
        rebuild(con)


def test_missing_parameter_rejected(con):
    insert(con, [1, 2, 3])
    con.execute("DELETE FROM working_sku")
    with pytest.raises(ValueError):
        rebuild(con)


def test_duplicate_parameter_rejected(con):
    insert(con, [1, 2, 3])
    con.execute("INSERT INTO working_sku VALUES ('A', 1, 2)")
    with pytest.raises(ValueError):
        rebuild(con)


def test_non_boolean_setting_rejected(con):
    insert(con, [1, 2, 3])
    with pytest.raises(ValueError):
        rebuild(con, "true")


def test_invalid_sales_rejected(con):
    insert(con, [1, -2, 3])
    with pytest.raises(ValueError):
        rebuild(con)


def test_independent_warehouse_and_sku(con):
    insert(con, [1, 2, 15])
    insert(con, [4, 8, 20], warehouse=2)
    insert(con, [1, 3, 18], sku="B")
    rebuild(con)
    assert values(con) == [1, 2, 2]
    assert values(con, warehouse=2) == [4, 8, 8]
    assert values(con, sku="B") == [1, 3, 3]


def test_source_preservation_and_idempotence(con):
    insert(con, [0, 3, 0, 2, 9, 0])
    original = con.execute(
        "SELECT * FROM restored_demand_series ORDER BY series_index"
    ).fetchall()
    rebuild(con)
    filtered = con.execute(
        "SELECT * FROM filtered_demand_series ORDER BY series_index"
    ).fetchall()
    assert [row[:-2] for row in filtered] == original
    assert con.execute(
        "SELECT * FROM restored_demand_series ORDER BY series_index"
    ).fetchall() == original
    assert stats(con)[5:] == (14, 8, 6, "filtered")
    assert sum(row[-1] for row in filtered) == 1
    rebuild(con)
    assert con.execute(
        "SELECT * FROM filtered_demand_series ORDER BY series_index"
    ).fetchall() == filtered


def test_default_matches_confirmed_configuration(con):
    insert(con, [1, 2, 20] + [0] * 100)
    create_outlier_statistics(con, {"demand": {}})
    create_filtered_demand_series(con)
    assert stats(con)[1:5] == (3, 1, 1, 2)
