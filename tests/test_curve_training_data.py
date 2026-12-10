import unittest
import numpy as np
import pandas as pd

from src.curve_training_data import (
    service_from_distribution, reconstruct_curve, prepare_training_data,
    HISTORY_FEATURES, MODEL_FEATURES,
)


class TestCurveTrainingData(unittest.TestCase):
    def test_exact_gap(self):
        np.testing.assert_allclose(
            service_from_distribution([0, 2], [50, 50], [0, 1, 2, 3]),
            [0, 50, 99.99, 99.99],
        )

    def test_support_above_zero(self):
        np.testing.assert_allclose(
            service_from_distribution([2, 4], [50, 50], [0, 1, 2, 3, 4]),
            [0, 100/3, 200/3, 250/3, 99.99],
        )

    def test_no_saturation_plateau(self):
        g = pd.DataFrame(dict(otz=[0, 2, 4], probability_pct=[50, 50, 0],
                              us2=[0, 99.99, 99.99]))
        r = reconstruct_curve(g)
        self.assertEqual(r.target_otz.tolist(), [0, 1, 2])
        self.assertEqual(r.is_observed_point.tolist(), [True, False, True])
        self.assertAlmostEqual(r.sample_weight.sum(), 1)

    def test_reject_wrong_reference(self):
        g = pd.DataFrame(dict(otz=[0, 2], probability_pct=[50, 50],
                              us2=[0, 90]))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            reconstruct_curve(g)

    def test_invalid_distributions(self):
        for q, p in [([0, 0], [50, 50]), ([0, 1], [50, -10]),
                     ([0], [100]), ([0, 1], [10, 10]),
                     ([0, 1.5], [50, 50])]:
            with self.subTest(q=q, p=p), self.assertRaises(ValueError):
                service_from_distribution(q, p, [0])

    def data(self):
        rows, fs = [], []
        for rank, sku, q in [(1, "A", 2), (2, "B", 6)]:
            keys = dict(sku=sku, warehouse_id=1,
                        forecast_start="2027-03-15", forecast_end="2027-03-21")
            fs.append({**keys, **dict.fromkeys(HISTORY_FEATURES, 1.),
                       "horizon_days": 7, "expected_horizon_demand": 2., "xyz": "X"})
            for v, p, u in [(0, 50, 0), (q, 50, 99.99)]:
                rows.append({**keys, "selection_rank": rank,
                             "history_end_date": "2026-12-04",
                             "otz": v, "probability_pct": p, "us2": u})
        return pd.DataFrame(rows), pd.DataFrame(fs)

    def test_equal_curve_weights_and_no_reference_inputs(self):
        curves, features = self.data()
        data = prepare_training_data(curves, features)
        self.assertEqual(len(data), 10)
        self.assertEqual(data.groupby("sku").sample_weight.sum().round(12).tolist(), [1., 1.])
        self.assertEqual(data.target_coverage_ratio.max(), 3.)
        self.assertTrue(set(MODEL_FEATURES).issubset(data.columns))
        self.assertFalse({"target_us2", "sku", "selection_rank", "is_observed_point",
                          "probability_pct", "sample_weight"} & set(MODEL_FEATURES))

    def test_missing_features(self):
        curves, features = self.data()
        with self.assertRaisesRegex(ValueError, "no matching"):
            prepare_training_data(curves, features.iloc[:1])

    def test_stale_feature_dates(self):
        curves, features = self.data()
        features["forecast_start"] = "2026-12-05"
        with self.assertRaisesRegex(ValueError, "no matching"):
            prepare_training_data(curves, features)

    def test_invalid_expected_demand(self):
        curves, features = self.data()
        features["expected_horizon_demand"] = 0.
        with self.assertRaisesRegex(ValueError, "Invalid historical"):
            prepare_training_data(curves, features)
