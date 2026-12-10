import unittest
import numpy as np
import pandas as pd
from pathlib import Path

from src.control_sample import select_control, proportional_allocation, clean_filename
from src.forecast_curve_loader import identify_file


def population():
    n = 300
    return pd.DataFrame({
        "sku": [f"SKU {i:03}" for i in range(n)], "warehouse_id": 78,
        "xyz": ["X"]*150+["Y"]*90+["Z"]*60,
        "is_report_candidate": [True]*290+[False]*10,
        "analysis_days": 60, "horizon_days": 14, "order_period_days": 7,
        "extra_stock_days": 7, "forecast_start": pd.Timestamp("2027-03-15"),
        "forecast_end": pd.Timestamp("2027-03-28"),
    })


class ControlSampleTests(unittest.TestCase):
    def test_proportional_allocation(self):
        p = proportional_allocation({"X": 50, "Y": 30, "Z": 20}, 17)
        self.assertEqual(p.to_dict(), {"X": 9, "Y": 5, "Z": 3})

    def test_infeasible_allocation(self):
        with self.assertRaises(ValueError):
            proportional_allocation({"X": 2}, 3)

    def test_no_overlap_and_no_pool_reserve(self):
        f = population()
        excluded = set(f.sku.iloc[:20])
        tasks, summary = select_control(f, excluded)
        self.assertEqual(len(tasks), 130)
        self.assertEqual(tasks.sku.nunique(), 130)
        self.assertFalse(set(tasks.sku) & excluded)
        self.assertFalse(set(tasks.sku) & set(f.loc[~f.is_report_candidate,"sku"]))
        self.assertEqual(summary.population.sum(), 270)
        self.assertEqual(summary.primary.sum(), 100)
        self.assertEqual(summary.reserve.sum(), 30)
        self.assertEqual(tasks.role.tolist(), ["primary"]*100+["reserve"]*30)
        self.assertEqual(tasks.selection_rank.tolist(), list(range(1,131)))

    def test_reproducible_under_row_reordering(self):
        f = population()
        a, s = select_control(f, [])
        b, t = select_control(f.sample(frac=1,random_state=4), [])
        pd.testing.assert_frame_equal(a,b)
        pd.testing.assert_frame_equal(s,t)

    def test_stratum_counts(self):
        tasks, s = select_control(population(), [])
        counts = tasks.groupby(["xyz","role"]).size()
        for row in s.itertuples():
            self.assertEqual(counts.loc[(row.xyz,"primary")], row.primary)
            self.assertEqual(counts.loc[(row.xyz,"reserve")], row.reserve)
            reserves = tasks[(tasks.xyz==row.xyz)&(tasks.role=="reserve")]
            self.assertEqual(reserves.stratum_order.tolist(), list(range(1,row.reserve+1)))

    def test_filename_matches_importer(self):
        sku = "БРЕНД A/B:3"
        name = clean_filename(sku, 5)
        self.assertEqual(identify_file(Path(name), {5: {"sku":sku}}), 5)

    def test_duplicate_sku_rejected(self):
        f = population()
        with self.assertRaises(ValueError):
            select_control(pd.concat([f,f.iloc[[0]]]), [])

if __name__ == "__main__":
    unittest.main()
