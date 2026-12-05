from datetime import date, timedelta

import duckdb
import pytest

from src.demand_preprocessing import (
    create_analysis_statistics,
    create_restored_demand_series,
)


@pytest.fixture
def config():
    return {
        "experiment": {
            "calculation_date": "2026-12-01",
            "history_end_date": "2026-11-30",
        }
    }


@pytest.fixture
def con(config):
    connection = duckdb.connect(":memory:")

    connection.execute("""
        CREATE TABLE working_sku (
            sku VARCHAR,
            warehouse_id INTEGER,
            analysis_months INTEGER,
            shortage_threshold_pct DOUBLE,
            restore_demand VARCHAR
        )
    """)

    connection.execute("""
        CREATE TABLE demand_time_series (
            sku VARCHAR,
            warehouse_id INTEGER,
            date DATE,
            sales BIGINT,
            is_shortage BOOLEAN
        )
    """)

    scenarios = [
        # SKU, shortage, unknown, previous, enabled, threshold
        ("SKU_A", 5, 0, 10, "Да", 50),
        ("SKU_B", 0, 0, 10, "Да", 50),
        ("SKU_C", 15, 0, 20, "Да", 50),
        ("SKU_D", 16, 0, 20, "Да", 50),
        ("SKU_E", 5, 0, 4, "Да", 50),
        ("SKU_F", 5, 1, 10, "Да", 50),
        ("SKU_G", 5, 0, 10, "Нет", 50),
        ("SKU_H", 14, 0, 14, "Да", 50),
        ("SKU_I", 0, 30, 10, "Да", 50),
        ("SKU_J", 1, 0, 1, "Да", 50),
        ("SKU_K", 5, 0, 10, "Да", 10),
    ]

    parameters = []
    rows = []

    analysis_start = date(2026, 11, 1)

    for (
        sku,
        shortage,
        unknown,
        previous,
        enabled,
        threshold,
    ) in scenarios:

        parameters.append(
            (sku, 1, 1, threshold, enabled)
        )

        for offset in range(1, previous + 1):
            rows.append((
                sku,
                1,
                analysis_start - timedelta(days=offset),
                offset,
                False,
            ))

        for offset in range(30):

            if offset < shortage:
                status = True

            elif offset < shortage + unknown:
                status = None

            else:
                status = False

            rows.append((
                sku,
                1,
                analysis_start + timedelta(days=offset),
                offset % 4,
                status,
            ))

    connection.executemany(
        "INSERT INTO working_sku VALUES (?, ?, ?, ?, ?)",
        parameters,
    )

    connection.executemany(
        "INSERT INTO demand_time_series VALUES (?, ?, ?, ?, ?)",
        rows,
    )

    create_analysis_statistics(connection, config)
    create_restored_demand_series(connection)

    yield connection

    connection.close()


def get_status(con, sku):
    return con.execute("""
        SELECT restoration_status
        FROM sku_analysis_statistics
        WHERE sku = ?
    """, [sku]).fetchall()[0][0]


def get_series(con, sku):
    return con.execute("""
        SELECT
            series_index,
            source_date,
            sales,
            is_shortage,
            is_historical_extension
        FROM restored_demand_series
        WHERE sku = ?
        ORDER BY series_index
    """, [sku]).fetchall()


def rebuild(con, config):
    create_analysis_statistics(con, config)
    create_restored_demand_series(con)


def test_statistics_coverage(con):
    assert con.execute("""
        SELECT COUNT(*)
        FROM sku_analysis_statistics
    """).fetchall()[0][0] == 11


def test_analysis_period_boundaries(con):
    result = con.execute("""
        SELECT
            analysis_start,
            analysis_end,
            analysis_days
        FROM sku_analysis_statistics
        WHERE sku = 'SKU_A'
    """).fetchall()[0]

    assert result == (
        date(2026, 11, 1),
        date(2026, 11, 30),
        30,
    )


def test_analysis_day_counts(con):
    result = con.execute("""
        SELECT
            shortage_days,
            non_shortage_days,
            unknown_days,
            available_previous_days
        FROM sku_analysis_statistics
        WHERE sku = 'SKU_A'
    """).fetchall()[0]

    assert result == (5, 25, 0, 10)


def test_shortage_share(con):
    result = con.execute("""
        SELECT shortage_pct
        FROM sku_analysis_statistics
        WHERE sku = 'SKU_A'
    """).fetchall()[0][0]

    assert result == pytest.approx(100 * 5 / 30)


def test_unknown_shortage_share(con):
    result = con.execute("""
        SELECT shortage_pct
        FROM sku_analysis_statistics
        WHERE sku = 'SKU_F'
    """).fetchall()[0][0]

    assert result is None


@pytest.mark.parametrize(
    "sku, expected_status",
    [
        ("SKU_A", "restored"),
        ("SKU_B", "no_shortage"),
        ("SKU_C", "disabled_by_threshold"),
        ("SKU_D", "disabled_by_threshold"),
        ("SKU_E", "insufficient_history"),
        ("SKU_F", "unknown_days"),
        ("SKU_G", "disabled_by_setting"),
        ("SKU_H", "restored"),
        ("SKU_I", "unknown_days"),
        ("SKU_J", "restored"),
        ("SKU_K", "disabled_by_threshold"),
    ],
)
def test_restoration_status(con, sku, expected_status):
    assert get_status(con, sku) == expected_status


def test_eligible_sku_count(con):
    assert con.execute("""
        SELECT COUNT(*)
        FROM sku_analysis_statistics
        WHERE is_eligible
    """).fetchall()[0][0] == 8


def test_excluded_sku_absent(con):
    for sku in ("SKU_E", "SKU_F", "SKU_I"):
        assert get_series(con, sku) == []


def test_series_length_preserved(con):
    result = con.execute("""
        SELECT sku, COUNT(*)
        FROM restored_demand_series
        GROUP BY sku
    """).fetchall()

    assert len(result) == 8
    assert all(count == 30 for _, count in result)


def test_total_series_rows(con):
    assert con.execute("""
        SELECT COUNT(*)
        FROM restored_demand_series
    """).fetchall()[0][0] == 240


def test_restored_series_has_no_shortage(con):
    for sku in ("SKU_A", "SKU_H", "SKU_J"):
        assert all(
            row[3] is False
            for row in get_series(con, sku)
        )


def test_historical_extension_count(con):
    for sku, expected in [
        ("SKU_A", 5),
        ("SKU_H", 14),
        ("SKU_J", 1),
    ]:
        series = get_series(con, sku)

        assert sum(row[4] for row in series) == expected


def test_nearest_previous_days_selected(con):
    series = get_series(con, "SKU_A")

    historical_dates = [
        row[1] for row in series if row[4]
    ]

    expected = [
        date(2026, 10, day)
        for day in range(27, 32)
    ]

    assert historical_dates == expected


def test_historical_values_preserved(con):
    series = get_series(con, "SKU_A")

    historical_sales = [
        row[2] for row in series if row[4]
    ]

    assert historical_sales == [5, 4, 3, 2, 1]


def test_current_values_preserved(con):
    series = get_series(con, "SKU_A")

    current_sales = [
        row[2] for row in series if not row[4]
    ]

    assert current_sales == [
        offset % 4
        for offset in range(5, 30)
    ]


def test_positive_sales_shortage_days_removed(con):
    series = get_series(con, "SKU_A")

    selected_dates = {
        row[1] for row in series
    }

    assert date(2026, 11, 2) not in selected_dates
    assert date(2026, 11, 3) not in selected_dates
    assert date(2026, 11, 4) not in selected_dates


def test_non_shortage_zero_sales_preserved(con):
    series = get_series(con, "SKU_A")

    assert any(
        row[1] == date(2026, 11, 9)
        and row[2] == 0
        and row[3] is False
        for row in series
    )


@pytest.mark.parametrize(
    "sku",
    ["SKU_B", "SKU_C", "SKU_D", "SKU_G", "SKU_K"],
)
def test_unrestored_series_unchanged(con, sku):
    series = get_series(con, sku)

    actual = [
        (row[1], row[2], row[3])
        for row in series
    ]

    expected = con.execute("""
        SELECT date, sales, is_shortage
        FROM demand_time_series
        WHERE sku = ?
            AND date BETWEEN
                DATE '2026-11-01'
                AND DATE '2026-11-30'
        ORDER BY date
    """, [sku]).fetchall()

    assert actual == expected
    assert not any(row[4] for row in series)


def test_series_index_integrity(con):
    series = get_series(con, "SKU_A")

    assert [
        row[0] for row in series
    ] == list(range(1, 31))


def test_chronological_order(con):
    series = get_series(con, "SKU_A")

    dates = [row[1] for row in series]

    assert dates == sorted(set(dates))


def test_no_unknown_days_in_final_series(con):
    assert con.execute("""
        SELECT COUNT(*)
        FROM restored_demand_series
        WHERE is_shortage IS NULL
    """).fetchall()[0][0] == 0


def test_unknown_previous_days_skipped(con, config):
    con.execute("""
        UPDATE demand_time_series
        SET is_shortage = NULL
        WHERE sku = 'SKU_A'
            AND date = DATE '2026-10-31'
    """)

    rebuild(con, config)

    series = get_series(con, "SKU_A")

    historical_dates = [
        row[1] for row in series if row[4]
    ]

    assert historical_dates == [
        date(2026, 10, day)
        for day in range(26, 31)
    ]


def test_shortage_previous_days_skipped(con, config):
    con.execute("""
        UPDATE demand_time_series
        SET is_shortage = TRUE
        WHERE sku = 'SKU_A'
            AND date = DATE '2026-10-31'
    """)

    rebuild(con, config)

    series = get_series(con, "SKU_A")

    historical_dates = [
        row[1] for row in series if row[4]
    ]

    assert historical_dates == [
        date(2026, 10, day)
        for day in range(26, 31)
    ]


def test_missing_current_day_excludes_sku(con, config):
    con.execute("""
        DELETE FROM demand_time_series
        WHERE sku = 'SKU_A'
            AND date = DATE '2026-11-30'
    """)

    rebuild(con, config)

    assert get_status(con, "SKU_A") == "unknown_days"
    assert get_series(con, "SKU_A") == []


def test_future_data_excluded(con, config):
    before = get_series(con, "SKU_A")

    con.execute("""
        INSERT INTO demand_time_series
        VALUES
            ('SKU_A', 1, DATE '2026-12-01', 999, FALSE),
            ('SKU_A', 1, DATE '2026-12-02', 999, TRUE)
    """)

    rebuild(con, config)

    assert get_series(con, "SKU_A") == before
    assert get_status(con, "SKU_A") == "restored"


def test_fixed_30_day_month_length(con, config):
    con.execute("""
        UPDATE working_sku
        SET analysis_months = 2
        WHERE sku = 'SKU_A'
    """)

    rebuild(con, config)

    result = con.execute("""
        SELECT
            analysis_start,
            analysis_days,
            unknown_days
        FROM sku_analysis_statistics
        WHERE sku = 'SKU_A'
    """).fetchall()[0]

    assert result == (
        date(2026, 10, 2),
        60,
        20,
    )


def test_source_data_preserved(con, config):
    before = con.execute("""
        SELECT *
        FROM demand_time_series
        ORDER BY sku, warehouse_id, date
    """).fetchall()

    rebuild(con, config)

    after = con.execute("""
        SELECT *
        FROM demand_time_series
        ORDER BY sku, warehouse_id, date
    """).fetchall()

    assert before == after


def test_repeatable_restoration(con, config):
    before = con.execute("""
        SELECT *
        FROM restored_demand_series
        ORDER BY sku, warehouse_id, series_index
    """).fetchall()

    rebuild(con, config)

    after = con.execute("""
        SELECT *
        FROM restored_demand_series
        ORDER BY sku, warehouse_id, series_index
    """).fetchall()

    assert before == after
