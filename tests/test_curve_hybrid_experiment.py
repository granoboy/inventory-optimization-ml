import unittest
import importlib.util
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.curve_training_data import CURVE_KEYS, HISTORY_FEATURES
from src.curve_model_experiment import bootstrap_service
from src.curve_hybrid_experiment import (
    simulate_demand, scaled_service, development_rows, cv_partitions,
    curve_metadata, predict_distribution, run_cv, fit_hybrid, predict_hybrid,
    fit_scale, scale_predictions,
)


def fixture():
    rows, fn, distributions = [], [], {}
    for i in range(15):
        keys = (f"SKU{i:02}", 1, pd.Timestamp("2027-03-15"), pd.Timestamp("2027-03-16"))
        meta = dict(zip(CURVE_KEYS, keys))
        context = {f: 1. for f in HISTORY_FEATURES}
        context.update(xyz="XYZ"[i % 3], expected_horizon_demand=2., horizon_days=2.)
        d = np.array([0., 2., 4.])
        distributions[keys] = d
        fn.append(dict(meta, fn_expected_demand=2., fn_demand_std=d.std()))
        for q, u in enumerate([0., 33.333333, 66.666666, 83.333333, 99.99]):
            rows.append(dict(meta, **context, target_otz=q, target_us2=u,
                             target_coverage_ratio=q / 2., sample_weight=.2,
                             is_observed_point=True))
    return pd.DataFrame(rows), pd.DataFrame(fn), distributions


class HybridTests(unittest.TestCase):
    def test_simulation_matches_baseline(self):
        d = simulate_demand([0, 1, 4], [1, 2], 42)
        np.testing.assert_allclose(scaled_service(d, np.arange(10), d.mean()),
                                   bootstrap_service([0, 1, 4], [1, 2], np.arange(10), 42))

    def test_scaled_service(self):
        np.testing.assert_allclose(scaled_service([0, 2, 4], [0, 1, 2, 4], 2),
                                   [0., 100/3, 200/3, 99.99])
        np.testing.assert_allclose(scaled_service([0, 2, 4], [0, 2, 4, 8], 4),
                                   [0., 100/3, 200/3, 99.99])

    def test_development_only(self):
        f, _, _ = fixture()
        s = pd.DataFrame({"sku": sorted(f.sku.unique()), "partition": ["train"] * 12 + ["test"] * 3})
        result = development_rows(f, s)
        self.assertEqual(result.sku.nunique(), 12)
        self.assertFalse(set(result.sku) & set(s.loc[s.partition == "test", "sku"]))

    def test_cv_skus_never_overlap(self):
        f, _, _ = fixture()
        all_val = []
        for tr, va in cv_partitions(f):
            self.assertFalse(tr & va)
            self.assertEqual(len(va), 3)
            all_val.extend(va)
        self.assertEqual(sorted(all_val), sorted(f.sku.unique()))

    def test_metadata_alignment(self):
        f, fn, d = fixture()
        m = curve_metadata(f, d, fn.sample(frac=1, random_state=2))
        np.testing.assert_allclose(m.mean_ratio, 1.)
        np.testing.assert_allclose(m.fn_cv, m.bootstrap_cv)
        with self.assertRaises(ValueError):
            curve_metadata(f, d, fn.iloc[:-1])

    def test_prediction_order(self):
        f, _, d = fixture()
        f = f.sample(frac=1, random_state=42)
        result = predict_distribution(f, d)
        self.assertTrue(np.allclose(result, f.target_us2, atol=1e-5))

    def test_cv_pipeline_with_mock_models(self):
        f, fn, d = fixture()
        m = curve_metadata(f, d, fn)
        def pred(_, a):
            return a.empirical_bootstrap.to_numpy()
        with patch("src.curve_hybrid_experiment.fit_catboost", return_value=None), \
             patch("src.curve_hybrid_experiment.predict_catboost", side_effect=pred), \
             patch("src.curve_hybrid_experiment.fit_hybrid", return_value=None), \
             patch("src.curve_hybrid_experiment.predict_hybrid", side_effect=pred), \
             patch("src.curve_hybrid_experiment.fit_scale", return_value=None), \
             patch("src.curve_hybrid_experiment.scale_predictions",
                   side_effect=lambda _, tr, va: np.ones(len(va))):
            result = run_cv(f, m, d)
        self.assertEqual(len(result), len(f))
        self.assertEqual(result.groupby("sku").fold.nunique().max(), 1)
        np.testing.assert_allclose(result.global_scale, result.ml_scale)
        np.testing.assert_allclose(result.oracle_mean, result.empirical_bootstrap)
        np.testing.assert_allclose(result.predicted_mean_ratio, 1.)

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "CatBoost not installed")
    def test_real_hybrid_models(self):
        f, fn, d = fixture()
        f["empirical_bootstrap"] = predict_distribution(f, d)
        m = curve_metadata(f, d, fn)
        # Nonconstant calibration labels for the smoke test.
        m["log_mean_ratio"] = np.linspace(-.2, .2, len(m))
        m["adi"] = np.linspace(1, 5, len(m))
        cal = fit_scale(m)
        ratios = scale_predictions(cal, m, m)
        self.assertTrue(np.isfinite(ratios).all())
        self.assertTrue((ratios > 0).all())
        hybrid = fit_hybrid(f)
        f["pred"] = predict_hybrid(hybrid, f)
        self.assertTrue(f.pred.between(0, 99.99).all())
        self.assertTrue((f.groupby(CURVE_KEYS).pred.diff().dropna() >= -1e-7).all())


if __name__ == "__main__":
    unittest.main()
