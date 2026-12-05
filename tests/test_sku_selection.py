import numpy as np
import pandas as pd
import pytest
import duckdb

from src.sku_selection import (
    select_representatives, scale_features, persist_selection, export_private,
)
from src.sku_features import SELECTION_FEATURES


def fixture(n=60, reserve=5):
    rng = np.random.default_rng(1234)
    size = n + reserve
    return pd.DataFrame({
        "sku": [f"S{i:04d}" for i in range(size)], "warehouse_id": 1,
        "report_status": ["candidate"] * n + ["reserve"] * reserve,
        "is_report_candidate": [True] * n + [False] * reserve,
        "is_report_reserve": [False] * n + [True] * reserve,
        "xyz": np.resize(["X", "Y", "Z"], size),
        "analysis_days": np.resize([30, 60, 90, 120], size),
        "horizon_days": np.resize([7, 14, 18, 35], size),
        "order_period_days": 7,
        "extra_stock_days": np.resize([0, 7, 11, 28], size),
        "forecast_start": "2026-12-04", "forecast_end": "2026-12-10",
        "positive_days": np.resize([1, 2, 4, 10], size),
        "expected_horizon_demand": np.exp(rng.uniform(-3, 7, size)),
        "adi": np.exp(rng.uniform(0, 4, size)),
        "positive_cv2": rng.uniform(0, 4, size),
        "max_sale_share": rng.uniform(0, 1, size),
        "late_sales_share": rng.uniform(0, 1, size),
        "longest_zero_run_share": rng.uniform(0, 1, size),
        "shortage_share": rng.uniform(0, 1, size),
        "future_coefficient_mean": rng.uniform(0.4, 1.5, size),
        "future_coefficient_cv": rng.uniform(0, 1, size),
    })


def test_log_transform_and_bounds():
    f = fixture()
    main = f.is_report_candidate.to_numpy()
    matrix, params = scale_features(f, main)
    assert matrix.shape == (len(f), len(SELECTION_FEATURES))
    assert matrix[main].min() >= 0
    assert matrix[main].max() <= 1
    assert params.set_index("feature").loc["expected_horizon_demand", "transform"] == "log"
    assert params.set_index("feature").loc["positive_cv2", "transform"] == "log1p"


def test_reserve_not_used_to_fit_scaling():
    f = fixture()
    main = f.is_report_candidate.to_numpy()
    _, p1 = scale_features(f, main)
    f.loc[~main, "expected_horizon_demand"] = 1e20
    m2, p2 = scale_features(f, main)
    pd.testing.assert_frame_equal(p1, p2)
    i = list(SELECTION_FEATURES).index("expected_horizon_demand")
    assert (m2[~main, i] > 1).all()


def test_mandatory_strata_and_extremes():
    f = fixture()
    r, c, _, _ = select_representatives(f, 40, [20, 40])
    main = f[f.is_report_candidate]
    mandatory = r[r.selection_reason != "farthest_first"]
    assert set(mandatory.horizon_days) == set(main.horizon_days)
    assert set(zip(mandatory.xyz, mandatory.analysis_days)) == set(zip(main.xyz, main.analysis_days))
    for col in SELECTION_FEATURES:
        assert mandatory[col].min() == main[col].min()
        assert mandatory[col].max() == main[col].max()
    assert c.iloc[-1].mandatory_complete


def test_deterministic_and_nested():
    f = fixture()
    r1, _, _, _ = select_representatives(f, 40)
    r2, _, _, _ = select_representatives(f.sample(frac=1, random_state=7), 50)
    assert list(r1.sku) == list(r2.sku.iloc[:40])


def test_nearest_assignment_matches_brute_force():
    f = fixture()
    r, c, _, a = select_representatives(f, 40, [30, 40])
    canonical = f.sort_values(["sku", "warehouse_id"]).reset_index(drop=True)
    matrix, _ = scale_features(canonical, canonical.is_report_candidate.to_numpy())
    ids = canonical.index[canonical.sku.isin(r.sku)]
    d = np.sqrt(((matrix[:, None, :] - matrix[ids][None, :, :])**2).mean(axis=2))
    assert np.allclose(a.nearest_distance, d.min(axis=1))
    byrank = dict(zip(r.selection_rank, r.sku))
    for idx, nr in enumerate(a.nearest_selection_rank):
        assigned = canonical.index[canonical.sku == byrank[nr]][0]
        assert np.sqrt(((matrix[idx] - matrix[assigned])**2).mean()) == pytest.approx(a.nearest_distance.iloc[idx])
    assert c.iloc[-1].main_p95 == pytest.approx(np.quantile(a.loc[a.is_report_candidate, "nearest_distance"], .95))


def test_coverage_nondecreasing_and_no_reserves():
    r, c, _, a = select_representatives(fixture(), 50, [25, 30, 40, 50])
    assert not r.is_report_reserve.any()
    assert not r.duplicated(["sku","warehouse_id"]).any()
    assert c.main_p95.is_monotonic_decreasing
    assert c.main_within_015_pct.is_monotonic_increasing
    assert c.reserve_p95.is_monotonic_decreasing
    assert (a.nearest_selection_rank > 0).all()


def test_all_candidates_if_budget_exceeds_pool():
    r, c, _, _ = select_representatives(fixture(20, 0), 100)
    assert len(r) == 20
    assert c.iloc[-1].main_max == 0
    assert c.iloc[-1].reserve_p95 is None


def test_identical_features_stop_at_mandatory():
    f = fixture(10, 0)
    for col in SELECTION_FEATURES:
        f[col] = f[col].iloc[0]
    f["xyz"] = "Z"
    r, c, p, a = select_representatives(f, 10)
    assert len(r) == 1
    assert c.iloc[-1].main_max == 0
    assert not p.used_in_distance.any()
    assert (a.nearest_selection_rank == 1).all()


def test_budget_too_small_fails():
    with pytest.raises(ValueError, match="mandatory seed"):
        select_representatives(fixture(), 2)


def test_duplicate_keys_fail():
    f = fixture()
    with pytest.raises(ValueError, match="unique"):
        select_representatives(pd.concat([f, f.iloc[:1]]))


def test_nonfinite_fails():
    f = fixture()
    f.loc[0, "adi"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        select_representatives(f)


def test_empty_main_pool_fails():
    with pytest.raises(ValueError, match="No main"):
        select_representatives(fixture(0, 5))


def test_persist_and_export(tmp_path):
    result = select_representatives(fixture(), 40)
    with duckdb.connect(":memory:") as con:
        persist_selection(con, result)
        assert con.execute("SELECT COUNT(*) FROM sku_selection_ranked").fetchone()[0] == 40
        assert con.execute("SELECT COUNT(*) FROM sku_selection_assignments").fetchone()[0] == 65
    export_private(tmp_path, result)
    path = tmp_path / "reports" / "private"
    assert len(pd.read_csv(path / "sku_selection_ranked.csv")) == 40
    assert len(pd.read_csv(path / "sku_selection_coverage.csv")) == len(result[1])


def test_run_end_to_end(tmp_path, monkeypatch, capsys):
    from src import sku_selection as module
    db = tmp_path / "test.duckdb"
    with duckdb.connect(str(db)) as con:
        con.register("features", fixture())
        con.execute("CREATE TABLE sku_curve_features AS SELECT * FROM features")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "load_config", lambda: {"paths": {"database": "test.duckdb"}})
    module.run(40)
    output = capsys.readouterr().out
    assert "Ranked representatives: 40" in output
    assert "Required coverage complete: True" in output
    assert (tmp_path / "reports/private/sku_selection_ranked.csv").exists()
