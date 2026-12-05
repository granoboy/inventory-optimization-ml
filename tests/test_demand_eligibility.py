from datetime import date, timedelta

import duckdb
import pytest

from src.demand_eligibility import create_report_candidates


END = date(2026, 12, 3)
CONFIG = {
    "experiment": {"calculation_date": "2026-12-04", "history_end_date": "2026-12-03"},
    "demand": {"average_sales_period_months": 12},
    "selection": {"allowed_analysis_months": [1, 2, 3, 4]},
}


@pytest.fixture
def con():
    c = duckdb.connect(":memory:")
    c.execute("""
        CREATE TABLE working_sku (
            sku VARCHAR, warehouse_id INTEGER, xyz VARCHAR, analysis_months INTEGER,
            actual_period_days INTEGER, min_sales_days INTEGER,
            order_period_days INTEGER, extra_stock_days INTEGER
        );
        CREATE TABLE sku_seasonality_statistics (
            sku VARCHAR, warehouse_id INTEGER, normalized_days BIGINT,
            normalized_positive_days BIGINT, future_coefficient_sum DOUBLE,
            horizon_days INTEGER
        );
        CREATE TABLE working_history (
            sku VARCHAR, warehouse_id INTEGER, date DATE, sales INTEGER
        );
        CREATE TABLE demand_time_series (
            sku VARCHAR, warehouse_id INTEGER, date DATE, sales INTEGER,
            is_shortage BOOLEAN
        );
    """)
    yield c
    c.close()


def add(c, *, sku="A", positive=(0, 1, 2), shortage=(), unknown=(),
        normalized=1, normalized_days=30, future=18, actual=5, minimum=3,
        classified_length=10, lifetime_extra=(), warehouse=1):
    c.execute("INSERT INTO working_sku VALUES (?, ?, 'Z', 1, ?, ?, 14, 4)",
              [sku, warehouse, actual, minimum])
    c.execute("INSERT INTO sku_seasonality_statistics VALUES (?, ?, ?, ?, ?, 18)",
              [sku, warehouse, normalized_days, normalized, future])
    raw = [(sku, warehouse, END - timedelta(days=i), 2)
           for i in (*positive, *lifetime_extra)]
    if raw:
        c.executemany("INSERT INTO working_history VALUES (?, ?, ?, ?)", raw)
    rows = [(sku, warehouse, END - timedelta(days=i), 2 if i in positive else 0,
             None if i in unknown else i in shortage)
            for i in range(classified_length)]
    if rows:
        c.executemany("INSERT INTO demand_time_series VALUES (?, ?, ?, ?, ?)", rows)


def row(c, sku="A"):
    return c.execute("SELECT * FROM sku_report_eligibility WHERE sku = ?", [sku]).fetchdf().iloc[0]


def build(c):
    create_report_candidates(c, CONFIG)


def test_candidate_with_one_positive_analysis_day(con):
    add(con)
    build(con)
    r = row(con)
    assert r.report_status == "candidate"
    assert r.normalized_positive_days == 1
    assert r.recent_positive_days == 3
    assert r.adjusted_positive_days == 3


@pytest.mark.parametrize("kwargs,status", [
    ({"normalized": 0}, "no_positive_normalized_sales"),
    ({"normalized_days": 0, "normalized": 0}, "no_normalized_history"),
    ({"future": 0}, "zero_forecast_horizon"),
    ({"positive": (0, 1)}, "insufficient_lifetime_sales"),
    ({"positive": (0, 5, 6)}, "insufficient_recent_sales"),
    ({"positive": (0, 5, 6), "shortage": (1, 2, 3)}, "reserve_actuality_disagreement"),
    ({"positive": (0, 1, 2), "shortage": (0, 1, 2)}, "reserve_actuality_disagreement"),
    ({"positive": (0, 7, 9), "classified_length": 4}, "reserve_uncertain_actuality"),
    ({"positive": (0, 7, 9), "unknown": (1,)}, "reserve_uncertain_actuality"),
])
def test_statuses(con, kwargs, status):
    add(con, **kwargs)
    build(con)
    assert row(con).report_status == status


def test_actuality_exact_date_boundary(con):
    add(con, positive=(0, 4, 5))
    build(con)
    r = row(con)
    assert r.recent_positive_days == 2
    assert r.adjusted_positive_days == 2
    assert r.lifetime_positive_days == 3


def test_aggregate_distinct_dates_across_warehouses(con):
    add(con, positive=(0, 1, 5))
    con.execute("INSERT INTO working_history VALUES ('A', 2, ?, 10)", [END])
    build(con)
    r = row(con)
    assert r.lifetime_positive_days == 3
    assert r.recent_positive_days == 2


def test_future_history_ignored(con):
    add(con, positive=(0, 1), lifetime_extra=(-1, -2))
    con.execute("INSERT INTO demand_time_series VALUES ('A', 1, ?, 2, FALSE)", [END + timedelta(days=1)])
    build(con)
    r = row(con)
    assert r.lifetime_positive_days == 2
    assert r.recent_positive_days == 2
    assert r.adjusted_positive_days == 2


def test_extended_actuality_skips_shortage_days(con):
    add(con, positive=(0, 5, 6), shortage=(1, 2, 3))
    build(con)
    r = row(con)
    assert r.adjusted_positive_days == 3
    assert r.known_nonshortage_days == 5
    assert r.adjusted_period_start.date() == END - timedelta(days=7)


def test_unknown_outside_selected_window_not_counted(con):
    add(con, positive=(0, 1, 2), unknown=(6,))
    build(con)
    assert row(con).unknown_days_in_adjusted_period == 0


def test_parameters_are_per_sku(con):
    add(con, sku="A", positive=(0, 4, 5), actual=6)
    add(con, sku="B", positive=(0, 4, 5), actual=5)
    build(con)
    assert row(con, "A").report_status == "candidate"
    assert row(con, "B").report_status == "insufficient_recent_sales"


@pytest.mark.parametrize("kwargs", [{"actual": 0}, {"minimum": -1}])
def test_invalid_parameters_raise(con, kwargs):
    add(con, **kwargs)
    with pytest.raises(ValueError):
        build(con)


def test_candidate_and_reserve_views_disjoint(con):
    add(con, sku="A")
    add(con, sku="B", positive=(0, 5, 6), shortage=(1, 2, 3))
    add(con, sku="C", normalized=0)
    build(con)
    assert con.execute("SELECT sku FROM report_candidates").fetchall() == [("A",)]
    assert con.execute("SELECT sku FROM report_candidate_reserve").fetchall() == [("B",)]
    assert con.execute("SELECT COUNT(*) FROM sku_report_eligibility").fetchone() == (3,)


def test_repeatability_and_preserved_source(con):
    add(con)
    before = con.execute("SELECT * FROM demand_time_series").fetchall()
    build(con)
    first = con.execute("SELECT * FROM sku_report_eligibility").fetchall()
    build(con)
    assert con.execute("SELECT * FROM sku_report_eligibility").fetchall() == first
    assert con.execute("SELECT * FROM demand_time_series").fetchall() == before


def test_run_reports_all_diagnostics(con, monkeypatch, capsys):
    from contextlib import nullcontext
    from src import demand_eligibility as module

    add(con)
    monkeypatch.setattr(module, "load_config", lambda: {
        **CONFIG, "paths": {"database": "unused.duckdb"}
    })
    monkeypatch.setattr(module.duckdb, "connect", lambda _: nullcontext(con))
    module.run()
    output = capsys.readouterr().out
    assert "ELIGIBILITY INVARIANTS" in output
    assert "Report candidate screening completed." in output
