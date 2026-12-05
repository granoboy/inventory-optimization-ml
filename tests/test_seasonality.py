from datetime import date
import math

import duckdb
import pytest

from src.seasonality import (
    get_settings,
    create_seasonality_profiles,
    create_seasonality_adjusted_series,
    create_seasonality_statistics,
)


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    connection.execute("""
        CREATE TABLE working_sku (
            sku VARCHAR, warehouse_id INTEGER, weekly_seasonality VARCHAR,
            horizon_days INTEGER
        );
        CREATE TABLE filtered_demand_series (
            sku VARCHAR, warehouse_id INTEGER, series_index BIGINT,
            source_date DATE, sales BIGINT, is_shortage BOOLEAN,
            is_historical_extension BOOLEAN, filtered_sales BIGINT,
            is_outlier BOOLEAN
        )
    """)
    yield connection
    connection.close()


def profile(**weeks):
    coefficients = [1.0] * 53
    for week, value in weeks.items():
        coefficients[int(week[1:]) - 1] = value
    return ", ".join(map(str, coefficients))


def insert(con, days, coefficients=None, sku="A", warehouse=1, horizon=9):
    if coefficients is None:
        coefficients = profile()
    con.execute("INSERT INTO working_sku VALUES (?, ?, ?, ?)",
                [sku, warehouse, coefficients, horizon])
    rows = [
        (sku, warehouse, i, day, sales, False, i == 1, filtered, sales != filtered)
        for i, (day, sales, filtered) in enumerate(days, 1)
    ]
    if rows:
        con.executemany(
            "INSERT INTO filtered_demand_series VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


def rebuild(con, settings=None, calculation_date="2026-12-28"):
    config = {"experiment": {"calculation_date": calculation_date}}
    if settings is not None:
        config["seasonality"] = settings
    create_seasonality_profiles(con, config)
    create_seasonality_adjusted_series(con)
    create_seasonality_statistics(con, config)


def result(con, sku="A", warehouse=1):
    return con.execute("""
        SELECT iso_week, raw_seasonality_coefficient, seasonality_coefficient,
            seasonal_day_excluded, normalized_sales
        FROM seasonality_adjusted_demand_series
        WHERE sku = ? AND warehouse_id = ? ORDER BY series_index
    """, [sku, warehouse]).fetchall()


def test_iso_weeks_and_thresholds(con):
    insert(con, [
        ("2025-12-29", 7, 4),  # ISO week 1 of 2026
        ("2026-01-05", 1, 1),  # week 2
        ("2026-01-12", 5, 5),  # week 3
        ("2026-01-19", 1, 1),  # week 4
        ("2026-12-28", 5, 5),  # week 53
        ("2027-01-01", 1, 1),  # week 53 of 2026
        ("2027-01-04", 0, 0),  # week 1 of 2027
    ], profile(w1=0.2, w2=0.1, w3=20, w4=10, w53=2))
    rebuild(con, calculation_date="2027-01-05")
    assert result(con) == [
        (1, 0.2, 0.2, False, 20.0),
        (2, 0.1, 0.0, True, None),
        (3, 20.0, 10.0, False, 0.5),
        (4, 10.0, 10.0, False, 0.1),
        (53, 2.0, 2.0, False, 2.5),
        (53, 2.0, 2.0, False, 0.5),
        (1, 0.2, 0.2, False, 0.0),
    ]


def test_future_horizon_crosses_iso_year(con):
    insert(con, [("2026-12-20", 4, 4)], profile(w53=0.1, w1=2), horizon=9)
    rebuild(con)
    row = con.execute("""
        SELECT forecast_start, forecast_end, horizon_days, future_zero_days,
            future_coefficient_sum, future_coefficient_mean,
            future_coefficient_min, future_coefficient_max, future_coefficient_std
        FROM sku_seasonality_statistics
    """).fetchone()
    assert row[:5] == (date(2026,12,28), date(2027,1,5), 9, 7, 4.0)
    assert row[5] == pytest.approx(4/9)
    assert row[6:8] == (0.0, 2.0)
    assert row[8] == pytest.approx(math.sqrt((7*(4/9)**2+2*(2-4/9)**2)/9))


def test_profiles_deduplicated_by_numeric_values(con):
    insert(con, [("2026-10-01", 4, 4)], profile(w40=2))
    insert(con, [("2026-10-01", 6, 6)], profile(w40=2.0).replace(", ", ","), sku="B")
    insert(con, [("2026-10-01", 3, 3)], profile(w40=3.0), warehouse=2)
    rebuild(con)
    assert con.execute("SELECT COUNT(*) FROM weekly_seasonality_profiles").fetchone()[0] == 106
    assert con.execute("SELECT COUNT(DISTINCT profile_id) FROM sku_seasonality_profiles").fetchone()[0] == 2
    assert result(con)[0][-1] == 2
    assert result(con, sku="B")[0][-1] == 3
    assert result(con, warehouse=2)[0][-1] == 1


def test_zero_coefficient_exclusion_and_statistics(con):
    insert(con, [("2026-01-05", 3, 3), ("2026-01-12", 6, 4),
                 ("2026-01-13", 0, 0)], profile(w2=0, w3=2))
    rebuild(con)
    assert con.execute("""
        SELECT historical_days, historical_excluded_days, normalized_days,
            normalized_positive_days, filtered_sales_total, excluded_sales,
            normalized_sales_total, normalized_daily_sales, has_normalized_history
        FROM sku_seasonality_statistics
    """).fetchone() == (3, 1, 2, 1, 7, 3, 2.0, 1.0, True)


def test_all_history_excluded(con):
    insert(con, [("2026-01-05", 3, 3)], profile(w2=.1))
    rebuild(con)
    assert con.execute("""
        SELECT normalized_days, normalized_sales_total, has_normalized_history
        FROM sku_seasonality_statistics
    """).fetchone() == (0, None, False)


def test_disable_seasonality(con):
    insert(con, [("2026-01-05", 4, 2)], profile(w2=.1, w53=.01))
    rebuild(con, {"weekly_enabled": False})
    assert result(con) == [(2, .1, 1.0, False, 2.0)]
    assert con.execute("""
        SELECT future_coefficient_sum, future_zero_days
        FROM sku_seasonality_statistics
    """).fetchone() == (9.0, 0)


def test_custom_thresholds(con):
    insert(con, [("2026-01-05", 8, 8), ("2026-01-12", 4, 4)],
           profile(w2=.5, w3=3))
    rebuild(con, {"weekly_min_coefficient": .6, "weekly_max_coefficient": 2})
    assert result(con) == [(2,.5,0.0,True,None),(3,3.0,2.0,False,2.0)]


@pytest.mark.parametrize("settings", [
    {"weekly_enabled": "true"}, {"weekly_min_coefficient": -1},
    {"weekly_min_coefficient": 1.1}, {"weekly_max_coefficient": .5},
    {"weekly_max_coefficient": math.inf}, {"weekly_min_coefficient": math.nan},
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        get_settings({"seasonality": settings})


@pytest.mark.parametrize("bad", [
    ",".join(["1"] * 52), ",".join(["1"] * 54),
    profile(w1=-1), profile(w1="nan"), profile(w1="inf"),
    profile(w1="abc"), profile(w1=""),
])
def test_invalid_profiles(con, bad):
    insert(con, [("2026-01-01", 2, 2)], bad)
    with pytest.raises(ValueError):
        rebuild(con)


def test_missing_profile(con):
    insert(con, [("2026-01-01", 2, 2)])
    con.execute("UPDATE working_sku SET weekly_seasonality = NULL")
    with pytest.raises(ValueError):
        rebuild(con)


def test_duplicate_sku_profile(con):
    insert(con, [("2026-01-01", 2, 2)])
    con.execute("INSERT INTO working_sku SELECT * FROM working_sku")
    with pytest.raises(ValueError):
        rebuild(con)


def test_filtered_sku_without_profile(con):
    insert(con, [("2026-01-01", 2, 2)])
    con.execute("DELETE FROM working_sku")
    with pytest.raises(ValueError):
        rebuild(con)


@pytest.mark.parametrize("horizon", [0, -1, None])
def test_invalid_horizon(con, horizon):
    insert(con, [("2026-01-01", 2, 2)], horizon=horizon)
    with pytest.raises(ValueError):
        rebuild(con)


def test_source_fields_and_repeatability(con):
    insert(con, [("2026-01-05", 5, 2), ("2026-01-12", 0, 0)],
           profile(w2=2, w3=.1))
    source = con.execute("SELECT * FROM filtered_demand_series ORDER BY series_index").fetchall()
    rebuild(con)
    first = con.execute("SELECT * FROM seasonality_adjusted_demand_series ORDER BY series_index").fetchall()
    assert [r[:-5] for r in first] == source
    assert con.execute("SELECT * FROM filtered_demand_series ORDER BY series_index").fetchall() == source
    rebuild(con)
    assert con.execute("SELECT * FROM seasonality_adjusted_demand_series ORDER BY series_index").fetchall() == first


def test_defaults():
    assert get_settings({}) == (True, .2, 10.0)
