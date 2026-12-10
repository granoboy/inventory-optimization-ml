import unittest
import importlib.util

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.curve_model_experiment import (
    bootstrap_service, empirical_predictions, monotonicity_violations,
    poisson_service, score_predictions, simulated_service, split_skus,
    model_inputs, predict_catboost, stable_seed, fit_catboost,
)
from src.curve_training_data import MODEL_FEATURES


class CurveModelTests(unittest.TestCase):
    def test_group_split(self):
        df = pd.DataFrame({"sku": [f"S{i}" for i in range(30)],
                           "xyz": list("XYZ") * 10})
        frame = pd.concat([df, df], ignore_index=True)
        a = split_skus(frame)
        b = split_skus(frame.sample(frac=1, random_state=4))
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(len(a), 30)
        self.assertEqual((a.partition == "test").sum(), 6)
        self.assertEqual(set(a[a.partition == "test"].xyz), set("XYZ"))

    def test_poisson_formula(self):
        q = np.arange(30)
        for mu in [.1, 1., 8., 50.]:
            support = np.arange(300)
            actual = poisson_service(mu, q)
            expected = np.minimum(99.99, 100 * (
                np.minimum(support[:, None], q) * poisson.pmf(support, mu)[:, None]
            ).sum(axis=0) / mu)
            np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_simulated_fill_rate(self):
        np.testing.assert_allclose(simulated_service([0, 1, 3, 4], [0, 1, 2, 4]),
                                   [0., 37.5, 62.5, 99.99])

    def test_bootstrap_constant(self):
        np.testing.assert_allclose(bootstrap_service([2, 2], [1, 0, 2], [0, 3, 6], 42, 100),
                                   [0., 50., 99.99])

    def test_bootstrap_repeatable(self):
        a = bootstrap_service([0, 0, 1, 3], [1, 2], np.arange(8), 123)
        b = bootstrap_service([0, 0, 1, 3], [1, 2], np.arange(8), 123)
        np.testing.assert_array_equal(a, b)
        self.assertTrue((np.diff(a) >= -1e-12).all())
        self.assertEqual(stable_seed(("sku", 1)), stable_seed(("sku", 1)))

    def test_bootstrap_invalid(self):
        with self.assertRaises(ValueError):
            bootstrap_service([0, 0], [1], [1], 42)
        with self.assertRaises(ValueError):
            bootstrap_service([1, -1], [1], [1], 42)

    def test_empirical_inputs_and_alignment(self):
        a = pd.DataFrame({"sku": ["a", "a"], "warehouse_id": [1, 1],
                          "forecast_start": pd.Timestamp("2027-03-15"),
                          "forecast_end": pd.Timestamp("2027-03-22"),
                          "horizon_days": 8, "expected_horizon_demand": 18.,
                          "target_otz": [18, 9]}, index=[9, 4])
        h = pd.DataFrame({"sku": ["a", "a", "a"], "warehouse_id": 1,
                          "series_index": [1, 2, 3], "normalized_sales": [2., 2., np.nan]})
        p = pd.DataFrame({"sku": ["a", "a"], "warehouse_id": 1,
                          "week_number": [11, 12], "effective_coefficient": [1., 2.]})
        np.testing.assert_allclose(empirical_predictions(a, h, p), [99.99, 50.])
        with self.assertRaises(ValueError):
            empirical_predictions(a.assign(expected_horizon_demand=17.), h, p)

    def test_curve_balanced_metrics(self):
        f = pd.DataFrame({"sku": ["a", "b", "b", "b"], "warehouse_id": 1,
                          "forecast_start": "2027-01-01", "forecast_end": "2027-01-03",
                          "target_us2": [80., 80., 90., 99.],
                          "is_observed_point": [True, True, False, False],
                          "demo": [90., 80., 90., 99.]})
        s = score_predictions(f, ["demo"])
        self.assertEqual(s.iloc[0].mae_pp, 5.)
        self.assertAlmostEqual(s.iloc[0].rmse_pp, np.sqrt(50))
        self.assertEqual(s.iloc[0].within_1pp_pct, 50.)
        self.assertEqual(s.iloc[1].curves, 2)
        self.assertEqual(s.iloc[2].points, 2)

    def test_monotonicity(self):
        f = pd.DataFrame({"sku": ["a", "a"], "warehouse_id": 1,
                          "forecast_start": "2027-01-01", "forecast_end": "2027-01-03",
                          "target_otz": [2, 1], "demo": [70., 80.]})
        self.assertEqual(monotonicity_violations(f, "demo"), 1)

    def test_feature_allowlist(self):
        f = pd.DataFrame({k: ["X"] if k == "xyz" else [1.] for k in MODEL_FEATURES})
        f["target_us2"] = 90.
        f["sku"] = "A"
        self.assertEqual(list(model_inputs(f).columns), MODEL_FEATURES)

    def test_prediction_boundary(self):
        class Dummy:
            def predict(self, data):
                return np.array([-2., 45., 110.])
        f = pd.DataFrame({k: ["X"] * 3 if k == "xyz" else [1.] * 3 for k in MODEL_FEATURES})
        f["target_otz"] = [0, 1, 2]
        np.testing.assert_allclose(predict_catboost(Dummy(), f), [0., 45., 99.99])


    @unittest.skipUnless(importlib.util.find_spec("catboost"), "CatBoost not installed")
    def test_catboost_fit_predict_monotone(self):
        rows = []
        for sku in range(6):
            for q in range(11):
                row = {key: 1. + sku / 10 for key in MODEL_FEATURES if key != "xyz"}
                row.update(sku=str(sku), warehouse_id=1, forecast_start="2027-03-15",
                           forecast_end="2027-03-25", xyz="XYZ"[sku % 3],
                           target_otz=q, target_coverage_ratio=q / 5.,
                           target_us2=min(99.99, q * 12. + sku), sample_weight=1./11)
                rows.append(row)
        f = pd.DataFrame(rows)
        model = fit_catboost(f)
        f["pred"] = predict_catboost(model, f)
        self.assertEqual(monotonicity_violations(f, "pred"), 0)
        self.assertTrue(f.pred.between(0, 99.99).all())
        self.assertTrue((f.loc[f.target_otz == 0, "pred"] == 0).all())


if __name__ == "__main__":
    unittest.main()
