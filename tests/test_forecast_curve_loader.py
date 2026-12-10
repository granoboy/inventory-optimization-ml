from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from openpyxl import Workbook

from src.forecast_curve_loader import identify_file, read_report, read_batch, persist
from src.curve_training_data import reconstruct_curve


class TestForecastCurveLoader(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ranking = pd.DataFrame([
            dict(selection_rank=1, sku="TEST / A", warehouse_id=1, horizon_days=7,
                 forecast_start="2027-03-15", forecast_end="2027-03-21"),
            dict(selection_rank=2, sku="TEST B", warehouse_id=1, horizon_days=7,
                 forecast_start="2027-03-15", forecast_end="2027-03-21"),
        ])

    def write(self, name="001_TEST_A.xlsx", rows=((0, 25, 0), (2, 75, 99.99)),
              headers=("Объём, ед.", "Вероятность, %", "Уровень сервиса II рода, %")):
        book = Workbook()
        sheet = book.active
        sheet.append(headers)
        for row in rows:
            sheet.append(row)
        path = self.root / name
        book.save(path)
        book.close()
        return path

    def batch(self, missing=(2,)):
        return read_batch(self.root, self.ranking, "2026-12-04", "2027-03-15", missing)

    def test_valid_discrete_curve_with_gap(self):
        points, stats = read_report(self.write())
        self.assertEqual(points.otz.tolist(), [0, 2])
        self.assertEqual(stats["fn_expected_demand"], 1.5)
        self.assertEqual(stats["max_otz_gap"], 2)

    def test_single_point_curve(self):
        _, stats = read_report(self.write(rows=((1, 100, 99.99),)))
        self.assertEqual(stats["point_count"], 1)
        self.assertEqual(stats["fn_demand_std"], 0)

    def test_probability_sum(self):
        with self.assertRaisesRegex(ValueError, "Probability sum"):
            read_report(self.write(rows=((0, 25, 0), (2, 70, 99.99))))

    def test_decreasing_service(self):
        with self.assertRaisesRegex(ValueError, "decreases"):
            read_report(self.write(rows=((0, 25, 90), (2, 75, 80))))

    def test_tiny_service_boundary_errors_clipped_and_formula_verified(self):
        points, stats = read_report(self.write(rows=(
            (0, 25, -0.000000002), (2, 74.9999, 99.9900065), (3, .0001, 99.99))))
        self.assertEqual(points.us2.tolist(), [0., 99.99, 99.99])
        self.assertEqual(stats["us2_boundary_corrections"], 2)
        self.assertAlmostEqual(stats["max_us2_boundary_correction_pp"], .0000065)
        self.assertEqual(reconstruct_curve(points).target_us2.iloc[-1], 99.99)

    def test_larger_boundary_errors_rejected(self):
        for u in (-.00002, 99.99002):
            with self.subTest(us2=u):
                with self.assertRaisesRegex(ValueError, "beyond boundary tolerance"):
                    read_report(self.write(rows=((0, 25, u), (2, 75, 99.99))))

    def test_interior_nonmonotonicity_tolerance_unchanged(self):
        with self.assertRaisesRegex(ValueError, "decreases"):
            read_report(self.write(rows=((0, 25, 0), (1, 25, 80.0000065), (2, 50, 80))))

    def test_boundary_clip_does_not_replace_formula_validation(self):
        points, _ = read_report(self.write(rows=((0, 25, 0), (1, 25, 99.9900065), (2, 50, 99.99))))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            reconstruct_curve(points)

    def test_duplicate_otz(self):
        with self.assertRaisesRegex(ValueError, "Duplicate OTZ"):
            read_report(self.write(rows=((2, 25, 80), (2, 75, 90))))

    def test_invalid_numeric(self):
        with self.assertRaisesRegex(ValueError, "not a finite number"):
            read_report(self.write(rows=((0, "invalid", 0), (2, 75, 99.99))))

    def test_missing_header(self):
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            read_report(self.write(headers=("Объём, ед.", "Вероятность, %", "other")))

    def test_explicit_missing_and_march_suffix(self):
        self.write("001_TEST_A_MAR.xlsx")
        points, imports = self.batch()
        self.assertEqual(len(imports), 1)
        self.assertEqual(points.sku.unique().tolist(), ["TEST / A"])
        self.assertEqual(points.selection_rank.unique().tolist(), [1])

    def test_unexpected_missing(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "Unexpected missing"):
            self.batch(missing=())

    def test_wrong_sku(self):
        self.write("001_WRONG.xlsx")
        with self.assertRaisesRegex(ValueError, "Filename does not match"):
            self.batch()

    def test_december(self):
        self.write("001_TEST_A_DEC.xlsx")
        with self.assertRaisesRegex(ValueError, "December control"):
            self.batch()

    def test_duplicate_rank(self):
        self.write()
        self.write("001_TEST_A_MAR.xlsx")
        with self.assertRaisesRegex(ValueError, "Duplicate rank"):
            self.batch()

    def test_stale_horizon(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "Stale or invalid horizon"):
            read_batch(self.root, self.ranking, "2026-12-04", "2027-02-15", [2])

    def test_persist(self):
        import duckdb
        self.write()
        points, imports = self.batch()
        with duckdb.connect(":memory:") as con:
            persist(con, points, imports)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM forecast_curves").fetchone()[0], 2)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM forecast_curve_imports").fetchone()[0], 1)
            persist(con, points, imports)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM forecast_curves").fetchone()[0], 2)
            with self.assertRaisesRegex(ValueError, "Duplicate curve point"):
                persist(con, pd.concat([points, points]), imports)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM forecast_curves").fetchone()[0], 2)
