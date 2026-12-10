import unittest
import pandas as pd

from src.development_extension import select_extension, validate_snapshot


def fixture():
    features = pd.DataFrame([dict(sku=f"SKU{i:04}", warehouse_id=1, xyz="XYZ"[i%3],
        analysis_days=60, horizon_days=14, order_period_days=7, extra_stock_days=7,
        forecast_start="2027-03-15", forecast_end="2027-03-28",
        is_report_candidate=True) for i in range(120)])
    ranked = features[["sku"]].copy()
    ranked.insert(0, "selection_rank", range(1, 121))
    return features, ranked, set(ranked.sku[:10]), set(ranked.sku[12:17])


class ExtensionTests(unittest.TestCase):
    def test_disjoint_and_reproducible(self):
        f, r, original, control = fixture()
        a = select_extension(f, r, original, control, 20, 2)
        b = select_extension(f.sample(frac=1, random_state=4), r.sample(frac=1, random_state=3),
                             original, control, 20, 2)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(len(a), 40)
        self.assertEqual(a.sku.nunique(), 40)
        self.assertFalse(set(a.sku) & (original | control))
        self.assertEqual(a.selection_rank.tolist(), list(range(1, 41)))
        self.assertEqual(a.groupby(["batch", "selection_strategy"]).size().tolist(), [10]*4)
        self.assertEqual(a.selection_strategy.tolist(), ["diversity", "population"]*20)
        self.assertEqual(a.filename.nunique(), 40)
        validate_snapshot(a, f, "2027-03-15", "2026-12-04")

    def test_snapshot_invalid(self):
        f, r, original, control = fixture()
        a = select_extension(f, r, original, control, 20, 2)
        a.loc[0, "forecast_end"] = "2027-03-29"
        with self.assertRaises(ValueError):
            validate_snapshot(a, f, "2027-03-15", "2026-12-04")

    def test_overlap_rejected(self):
        f, r, original, control = fixture()
        with self.assertRaises(ValueError):
            select_extension(f, r, original, control | original, 20, 2)


if __name__ == "__main__":
    unittest.main()
