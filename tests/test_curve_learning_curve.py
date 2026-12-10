import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from src.curve_hybrid_experiment import curve_metadata, cv_partitions
from src.curve_training_data import CURVE_KEYS, HISTORY_FEATURES
from src.curve_learning_curve import nested_order, learning_curve, enforce_curve_invariants


def fixture():
    rows, fn, distributions = [], [], {}
    for i in range(30):
        keys = (f"SKU{i:02}", 1, pd.Timestamp("2027-03-15"), pd.Timestamp("2027-03-16"))
        context = dict(zip(CURVE_KEYS, keys))
        features = {f: 1. for f in HISTORY_FEATURES}
        features.update(xyz="XYZ"[i % 3], expected_horizon_demand=2., horizon_days=2.)
        d = np.array([0., 2., 4.])
        distributions[keys] = d
        fn.append(dict(context, fn_expected_demand=2., fn_demand_std=d.std()))
        for q, u in enumerate([0., 100/3, 200/3, 250/3, 99.99]):
            rows.append(dict(context, **features, target_otz=q, target_us2=u,
                target_coverage_ratio=q/2, sample_weight=.2, is_observed_point=True))
    frame = pd.DataFrame(rows)
    return frame, curve_metadata(frame, distributions, pd.DataFrame(fn)), distributions


class LearningCurveTests(unittest.TestCase):
    def test_nested_order(self):
        _, meta, _ = fixture()
        train, val = next(cv_partitions(meta))
        order = nested_order(meta, train, 42)
        self.assertEqual(set(order), train)
        self.assertEqual(len(order), len(train))
        self.assertFalse(set(order) & val)
        self.assertEqual(order, nested_order(meta.sample(frac=1, random_state=1), train, 42))
        self.assertNotEqual(order, nested_order(meta, train, 43))
        for n in (3, 6, 12):
            counts = meta.loc[meta.sku.isin(order[:n])].groupby("xyz").size()
            self.assertEqual(counts.tolist(), [n//3]*3)

    def test_aggregated_oof_and_disjoint_nested_subsets(self):
        frame, meta, distributions = fixture()
        def mock_fit(tr, va, tm, vm, d):
            self.assertFalse(set(tr.sku) & set(va.sku))
            self.assertEqual(set(tr.sku), set(tm.sku))
            self.assertEqual(set(va.sku), set(vm.sku))
            return tuple(x.assign(catboost=x.empirical_bootstrap,
                ml_scale=x.empirical_bootstrap, hybrid_catboost=x.empirical_bootstrap)
                for x in (tr, va))
        with patch("src.curve_learning_curve.fit_predict", side_effect=mock_fit):
            base, summary, repeats, folds, a = learning_curve(frame, meta, distributions, (6, 12), 2)
        self.assertEqual(len(summary), 9)
        self.assertEqual(len(repeats), 15)
        self.assertEqual(len(folds), 75)
        self.assertTrue(repeats.curves.eq(30).all())
        self.assertTrue(summary.loc[summary["size"].eq("full"), "repeat_mae_sd"].isna().all())
        self.assertTrue(summary.validation_mae_pp.abs().lt(1e-8).all())
        self.assertEqual(len(base), 2)
        for fold, g in a.groupby("fold"):
            for rep in (1, 2):
                sub = g.loc[g.repeat.eq(rep)]
                small = set(sub.loc[sub["size"].eq("6") & sub.role.eq("train"), "sku"])
                large = set(sub.loc[sub["size"].eq("12") & sub.role.eq("train"), "sku"])
                val = set(sub.loc[sub["size"].eq("6") & sub.role.eq("validation"), "sku"])
                self.assertEqual(len(small), 6)
                self.assertEqual(len(large), 12)
                self.assertTrue(small < large)
                self.assertFalse(large & val)
                self.assertEqual(val, set(g.loc[g["size"].eq("full") & g.role.eq("validation"), "sku"]))

    def test_monotone_projection(self):
        frame, _, _ = fixture()
        f = frame.iloc[:5].copy()
        f["catboost"] = [0., 30., 60., 59., 99.99]
        f = f.sample(frac=1, random_state=42)
        diag = enforce_curve_invariants(f, "catboost")
        self.assertEqual(diag["raw_reverse_steps"], 1)
        self.assertEqual(diag["corrected_curves"], 1)
        self.assertAlmostEqual(diag["max_raw_drop_pp"], 1.)
        self.assertAlmostEqual(diag["max_correction_pp"], .5)
        np.testing.assert_allclose(f.sort_values("target_otz").catboost, [0, 30, 59.5, 59.5, 99.99])

    def test_valid_curve_unchanged_and_invalid_rejected(self):
        frame, _, _ = fixture()
        f = frame.iloc[:5].copy()
        f["catboost"] = f.target_us2
        before = f.catboost.copy()
        diag = enforce_curve_invariants(f, "catboost")
        self.assertEqual(diag["corrected_curves"], 0)
        pd.testing.assert_series_equal(f.catboost, before)
        f.loc[f.target_otz.eq(0), "catboost"] = 1.
        with self.assertRaisesRegex(ValueError, "zero_stock=1"):
            enforce_curve_invariants(f, "catboost")
        f["catboost"] = before
        f.loc[f.target_otz.eq(1), "catboost"] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid=1"):
            enforce_curve_invariants(f, "catboost")

    def test_invalid_sizes(self):
        frame, meta, distributions = fixture()
        with self.assertRaises(ValueError):
            learning_curve(frame, meta, distributions, (25,), 2)


if __name__ == "__main__":
    unittest.main()
