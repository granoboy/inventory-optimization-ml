import unittest
import numpy as np
import pandas as pd

from src.curve_decision_diagnostics import inverse_diagnostics, summarize


def curve(pred=(0, 60, 85, 99.99)):
    return pd.DataFrame(dict(sku="A", warehouse_id=78, forecast_start="2027-03-15",
        forecast_end="2027-03-20", xyz="Z", target_otz=[0,1,2,3],
        target_us2=[0,75,95,99.99], model=pred))


class InverseDiagnosticsTests(unittest.TestCase):
    def test_integer_minimum_and_overstock(self):
        r = inverse_diagnostics(curve(), ["model"], [70,90])
        self.assertEqual(list(r.reference_otz), [1,2])
        self.assertEqual(list(r.predicted_otz), [2,3])
        self.assertEqual(list(r.otz_delta), [1,1])

    def test_shortfall_and_understock(self):
        r = inverse_diagnostics(curve((0,90,96,99.99)), ["model"], [90])
        self.assertEqual(r.predicted_otz.iloc[0], 1)
        self.assertEqual(r.otz_delta.iloc[0], -1)
        self.assertAlmostEqual(r.fn_service_shortfall_pp.iloc[0], 15)
        self.assertFalse(r.meets_fn_target.iloc[0])

    def test_unreached_not_clipped_to_grid(self):
        r = inverse_diagnostics(curve((0,50,70,80)), ["model"], [70,99])
        self.assertFalse(r.reached_on_grid.iloc[1])
        self.assertTrue(pd.isna(r.predicted_otz.iloc[1]))
        s = summarize(r, ["method"]).iloc[0]
        self.assertEqual(s.reached, 1)
        self.assertEqual(s.not_reached, 1)
        self.assertEqual(s.fn_target_met_and_reached_pct_all, 50)
        self.assertEqual(s.fn_target_met_pct_among_reached, 100)

    def test_invalid_grid_rejected(self):
        with self.assertRaises(ValueError):
            inverse_diagnostics(curve().iloc[[0,2,3]], ["model"], [70])

    def test_nonmonotonic_rejected(self):
        with self.assertRaises(ValueError):
            inverse_diagnostics(curve((0,80,70,99)), ["model"], [70])

    def test_exact_threshold(self):
        r = inverse_diagnostics(curve((0,75,95,99.99)), ["model"], [95])
        self.assertEqual(r.predicted_otz.iloc[0], 2)
        self.assertEqual(r.otz_delta.iloc[0], 0)
        self.assertTrue(r.meets_fn_target.iloc[0])
