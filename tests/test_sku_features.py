import math
from datetime import date, timedelta

import duckdb
import pytest

from src.sku_features import SELECTION_FEATURES, create_sku_features


@pytest.fixture
def con():
    c = duckdb.connect(":memory:")
    c.execute("""
        CREATE TABLE sku_report_eligibility (
            sku VARCHAR, warehouse_id INTEGER, report_status VARCHAR,
            is_report_candidate BOOLEAN, is_report_reserve BOOLEAN,
            xyz VARCHAR, analysis_months INTEGER, order_period_days INTEGER,
            extra_stock_days INTEGER, horizon_days INTEGER,
            forecast_start DATE, forecast_end DATE,
            normalized_days BIGINT, normalized_positive_days BIGINT,
            normalized_sales_total DOUBLE, historical_excluded_days BIGINT,
            historical_mean_coefficient DOUBLE, future_zero_days BIGINT,
            future_coefficient_sum DOUBLE, future_coefficient_mean DOUBLE,
            future_coefficient_min DOUBLE, future_coefficient_max DOUBLE,
            future_coefficient_std DOUBLE,
            lifetime_positive_days BIGINT, recent_positive_days BIGINT,
            adjusted_positive_days BIGINT
        );
        CREATE TABLE seasonality_adjusted_demand_series (
            sku VARCHAR, warehouse_id INTEGER, series_index INTEGER,
            source_date DATE, normalized_sales DOUBLE
        );
        CREATE TABLE sku_analysis_statistics (
            sku VARCHAR, warehouse_id INTEGER, analysis_days INTEGER,
            restoration_status VARCHAR, shortage_days INTEGER, shortage_pct DOUBLE
        );
        CREATE TABLE sku_outlier_statistics (
            sku VARCHAR, warehouse_id INTEGER, actual_filtered_days INTEGER,
            removed_sales DOUBLE, sales_before DOUBLE
        );
        CREATE TABLE sku_seasonality_profiles (
            sku VARCHAR, warehouse_id INTEGER, profile_id VARCHAR
        );
    """)
    yield c
    c.close()


def add(c, x, sku="A", warehouse=1, candidate=True, reserve=False,
        horizon=10, future_mean=2, future_std=0.5, shortage_pct=25):
    active = [v for v in x if v is not None]
    n, k, total = len(active), sum(v > 0 for v in active), sum(active)
    c.execute("""
        INSERT INTO sku_report_eligibility VALUES
        (?, ?, ?, ?, ?, 'Z', 1, 7, ?, ?, '2026-12-04', ?, ?, ?, ?, ?,
         1.0, 0, ?, ?, 1.0, 3.0, ?, 10, 7, 6)
    """, [sku, warehouse, "candidate" if candidate else "reserve" if reserve else "excluded",
          candidate, reserve, horizon - 7, horizon,
          date(2026, 12, 4) + timedelta(days=horizon-1),
          n, k, total, len(x)-n, horizon*future_mean, future_mean, future_std])
    c.executemany("INSERT INTO seasonality_adjusted_demand_series VALUES (?, ?, ?, ?, ?)",
                  [(sku, warehouse, i+1, date(2026, 11, 1) + timedelta(days=i), v)
                   for i, v in enumerate(x)])
    c.execute("INSERT INTO sku_analysis_statistics VALUES (?, ?, ?, 'restored', ?, ?)",
              [sku, warehouse, len(x), round(len(x)*shortage_pct/100), shortage_pct])
    c.execute("INSERT INTO sku_outlier_statistics VALUES (?, ?, 1, 2, 10)", [sku, warehouse])
    c.execute("INSERT INTO sku_seasonality_profiles VALUES (?, ?, 'p')", [sku, warehouse])


def row(c, sku="A", warehouse=1):
    return c.execute("SELECT * FROM sku_curve_features WHERE sku=? AND warehouse_id=?",
                     [sku, warehouse]).fetchdf().iloc[0]


def test_basic_features(con):
    add(con, [0, 2, 0, 6])
    assert create_sku_features(con) == (0, 0, 0, 0, 0)
    r = row(con)
    assert r.daily_mean == 2
    assert r.daily_std == pytest.approx(math.sqrt(6))
    assert r.positive_mean == 4
    assert r.positive_cv2 == pytest.approx(0.25)
    assert r.adi == 2
    assert r.positive_day_share == 0.5
    assert r.zero_day_share == 0.5
    assert r.max_sale_share == 0.75
    assert r.positive_median == 4
    assert r.positive_p90 == pytest.approx(5.6)
    assert r.late_sales_share == 0.75
    assert r.expected_horizon_demand == 40
    assert r.future_coefficient_cv == 0.25
    assert r.shortage_share == 0.25
    assert r.removed_sales_share == 0.2


def test_one_positive_day_preserved(con):
    add(con, [0, 0, 3, 0])
    create_sku_features(con)
    r = row(con)
    assert r.positive_cv2 == 0
    assert r.adi == 4
    assert r.max_sale_share == 1
    assert r.trailing_zero_days == 1
    assert math.isnan(r.mean_inter_sale_gap)
    assert all(math.isfinite(r[f]) for f in SELECTION_FEATURES)


def test_excluded_seasonal_days_are_not_zero_days(con):
    add(con, [2, None, 0, None, 4, 0])
    create_sku_features(con)
    r = row(con)
    assert r.active_days == 4
    assert r.historical_excluded_days == 2
    assert r.adi == 2
    assert r.daily_mean == 1.5
    assert r.mean_inter_sale_gap == 2
    assert r.trailing_zero_days == 1


def test_inter_sale_gap_cv(con):
    add(con, [1, 1, 0, 0, 1, 0])
    create_sku_features(con)
    r = row(con)
    assert r.mean_inter_sale_gap == 2
    assert r.inter_sale_gap_cv == 0.5
    assert r.longest_zero_run == 2
    assert r.longest_zero_run_share == pytest.approx(2/6)


def test_constant_sales(con):
    add(con, [5] * 6, future_mean=1, future_std=0)
    create_sku_features(con)
    r = row(con)
    assert r.adi == 1
    assert r.daily_cv == r.positive_cv2 == r.future_coefficient_cv == 0
    assert r.late_sales_share == 0.5


def test_two_pools_and_excluded(con):
    add(con, [0, 4], sku="A")
    add(con, [0, 2], sku="B", candidate=False, reserve=True)
    add(con, [0, 0], sku="C", candidate=False)
    create_sku_features(con)
    assert con.execute("SELECT sku FROM sku_curve_features ORDER BY sku").fetchall() == [("A",), ("B",)]


def test_separate_sku_warehouse_keys(con):
    add(con, [2, 2], warehouse=1)
    add(con, [0, 8], warehouse=2)
    create_sku_features(con)
    assert row(con, warehouse=1).daily_mean == 2
    assert row(con, warehouse=2).daily_mean == 4


def test_missing_join_rejected(con):
    add(con, [1, 2])
    con.execute("DELETE FROM sku_outlier_statistics")
    with pytest.raises(ValueError, match="integrity"):
        create_sku_features(con)


def test_duplicate_key_rejected(con):
    add(con, [1, 2])
    con.execute("INSERT INTO sku_seasonality_profiles SELECT * FROM sku_seasonality_profiles")
    with pytest.raises(ValueError, match="integrity"):
        create_sku_features(con)


def test_inconsistent_source_statistics_rejected(con):
    add(con, [1, 2])
    con.execute("UPDATE sku_report_eligibility SET normalized_sales_total=99")
    with pytest.raises(ValueError, match="input_mismatch=1"):
        create_sku_features(con)


def test_invalid_shortage_feature_rejected(con):
    add(con, [1, 2], shortage_pct=101)
    with pytest.raises(ValueError, match="integrity"):
        create_sku_features(con)


def test_repeatability_and_source_preservation(con):
    add(con, [1, 0, None, 2])
    before = con.execute("SELECT * FROM seasonality_adjusted_demand_series").fetchall()
    create_sku_features(con)
    first = con.execute("SELECT * FROM sku_curve_features").fetchall()
    create_sku_features(con)
    assert con.execute("SELECT * FROM sku_curve_features").fetchall() == first
    assert con.execute("SELECT * FROM seasonality_adjusted_demand_series").fetchall() == before


def test_run_diagnostics(con, monkeypatch, capsys):
    from contextlib import nullcontext
    from src import sku_features as module
    add(con, [1, 0, 2])
    monkeypatch.setattr(module, "load_config", lambda: {"paths": {"database": "unused"}})
    monkeypatch.setattr(module.duckdb, "connect", lambda _: nullcontext(con))
    module.run()
    output = capsys.readouterr().out
    assert "SELECTION FEATURE DISTRIBUTIONS" in output
    assert "SKU feature space created successfully." in output
