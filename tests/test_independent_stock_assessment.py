from datetime import date, timedelta

import duckdb
import pytest

from src.independent_stock_assessment import (
    Settings, prepare_windows, create_targets, create_effectiveness,
    validate_history, backtest_summary,
)

END = date(2026, 12, 4)
SETTINGS = Settings(target_horizon_cycles=5, feedback_days=10,
                    demand_lookback_days=30, min_reference_days=5,
                    min_reference_positive_days=2, min_target_windows=3,
                    validation_windows=2)


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute("""
        CREATE TABLE working_sku(sku VARCHAR, warehouse_id INTEGER,
            horizon_days INTEGER);
        INSERT INTO working_sku VALUES ('A',78,5),('B',78,5),
            ('C',78,5),('D',78,5);
        CREATE TABLE demand_time_series(sku VARCHAR,warehouse_id INTEGER,
            date DATE,sales INTEGER,free_stock INTEGER,stock_known BOOLEAN,
            is_shortage BOOLEAN);
    """)
    rows = []
    for sku in "ABCD":
        for i in range(-70, 1):
            sales, stock, known, shortage = 2, 20, True, False
            if sku == "B" and i in (-3,-2):
                sales, stock, shortage = 0, 0, True
            if sku == "C" and i >= -6:
                sales, stock, shortage = 0, 0, True
            if sku == "D" and i == -1:
                sales, stock, known, shortage = 0, None, False, None
            rows.append((sku,78,END+timedelta(days=i),sales,stock,known,shortage))
    c.executemany("INSERT INTO demand_time_series VALUES (?,?,?,?,?,?,?)",rows)
    yield c
    c.close()


def run(con):
    validate_history(con, END)
    prepare_windows(con, SETTINGS, END)
    create_targets(con, SETTINGS, END)
    create_effectiveness(con, SETTINGS, END)


def test_constant_calendar_target(con):
    run(con)
    assert con.execute("""SELECT target_mean,target_mean_max,target_p80,
        target_weighted_mean,usable_windows FROM sku_independent_targets
        WHERE sku='A'""").fetchone() == (10,10,10,10,21)


def test_censored_target_windows_excluded(con):
    run(con)
    assert con.execute("SELECT COUNT(*) FROM _assessment_windows WHERE sku='B' AND date>=?",[END-timedelta(days=3)]).fetchone()[0] == 0
    assert con.execute("SELECT target_mean FROM sku_independent_targets WHERE sku='B'").fetchone()[0] == 10


def test_lost_demand_and_us2(con):
    run(con)
    row = con.execute("""SELECT observed_sales,estimated_lost_sales,
        estimated_actual_us2,min_free_stock,feedback_status
        FROM sku_independent_effectiveness WHERE sku='B'""").fetchone()
    assert row == (16,4,80,0,"ready")


def test_chronic_shortage_not_hundred_percent(con):
    run(con)
    assert con.execute("""SELECT feedback_status,estimated_actual_us2,
        estimated_lost_sales FROM sku_independent_effectiveness
        WHERE sku='C'""").fetchone() == ("high_shortage",None,14)


def test_unknown_stock_blocks_feedback(con):
    run(con)
    assert con.execute("""SELECT feedback_status,estimated_actual_us2
        FROM sku_independent_effectiveness WHERE sku='D'""").fetchone() == ("insufficient_history",None)


def test_future_sales_do_not_change_target(con):
    run(con)
    old = con.execute("SELECT sku,target_mean FROM sku_independent_targets ORDER BY sku").fetchall()
    con.execute("INSERT INTO demand_time_series VALUES ('A',78,?,9999,20,true,false)",[END+timedelta(days=1)])
    run(con)
    assert con.execute("SELECT sku,target_mean FROM sku_independent_targets ORDER BY sku").fetchall()==old


def test_backtest_no_lookahead(con):
    run(con)
    old = con.execute("SELECT target_mean FROM stock_target_backtest WHERE sku='A' AND fold=1").fetchone()
    con.execute("UPDATE demand_time_series SET sales=100 WHERE sku='A' AND date>?",[END-timedelta(days=5)])
    run(con)
    assert con.execute("SELECT target_mean FROM stock_target_backtest WHERE sku='A' AND fold=1").fetchone()==old
    assert con.execute("SELECT observed_future_demand FROM stock_target_backtest WHERE sku='A' AND fold=1").fetchone()[0]==500


def test_missing_calendar_day_excludes_window(con):
    con.execute("DELETE FROM demand_time_series WHERE sku='A' AND date=?",[END-timedelta(days=2)])
    run(con)
    assert con.execute("SELECT COUNT(*) FROM _assessment_windows WHERE sku='A' AND date>=?",[END-timedelta(days=2)]).fetchone()[0]==0
    assert con.execute("SELECT estimated_actual_us2 FROM sku_independent_effectiveness WHERE sku='A'").fetchone()[0] is None


def test_duplicate_rejected(con):
    con.execute("INSERT INTO demand_time_series SELECT * FROM demand_time_series LIMIT 1")
    with pytest.raises(ValueError,match="duplicates"):
        validate_history(con,END)


def test_summary_same_cases(con):
    run(con)
    summary=backtest_summary(con)
    assert len(summary)==4
    assert summary.cases.nunique()==1
    assert (summary.mae_units==0).all()


def test_no_demand_not_perfect_service(con):
    con.execute("UPDATE demand_time_series SET sales=0 WHERE sku='A'")
    run(con)
    assert con.execute("SELECT feedback_status,estimated_actual_us2 FROM sku_independent_effectiveness WHERE sku='A'").fetchone()==("no_observed_demand",None)


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings.from_config({"independent_assessment":{"max_shortage_share":0}})


def test_individual_lookback_for_different_horizons(con):
    con.execute("UPDATE working_sku SET horizon_days=7 WHERE sku='B'")
    con.execute("UPDATE demand_time_series SET sales=2, free_stock=20, stock_known=true, is_shortage=false WHERE sku='B'")
    run(con)
    assert con.execute("""SELECT sku,h,target_lookback_days,usable_windows,target_mean
        FROM sku_independent_targets WHERE sku IN ('A','B') ORDER BY sku""").fetchall() == [
            ("A",5,25,21,10), ("B",7,35,29,14)]
    assert con.execute("""SELECT COUNT(*) FROM stock_target_backtest
        WHERE target_lookback_days <> 5*h""").fetchone()[0] == 0


def test_individual_lookback_boundary(con):
    con.execute("UPDATE demand_time_series SET sales=10000 WHERE sku='A' AND date=?",
                [END-timedelta(days=25)])
    run(con)
    assert con.execute("SELECT max_volume FROM sku_independent_targets WHERE sku='A'").fetchone()[0] == 10
    con.execute("UPDATE demand_time_series SET sales=10000 WHERE sku='A' AND date=?",
                [END-timedelta(days=24)])
    run(con)
    assert con.execute("SELECT max_volume FROM sku_independent_targets WHERE sku='A'").fetchone()[0] == 10008


def test_need_two_horizons():
    with pytest.raises(ValueError,match="two target horizons"):
        Settings.from_config({"independent_assessment":{"target_horizon_cycles":1}})
