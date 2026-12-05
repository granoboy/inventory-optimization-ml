import duckdb
import pytest

from src.data_preparation import create_working_views


@pytest.fixture
def prepared_database():
    config = {
        "experiment": {
            "calculation_date": "2026-12-04",
            "history_end_date": "2026-12-03"
        },
        "warehouse": {
            "main_id": 1,
            "child_ids": [2]
        },
        "selection": {
            "allowed_analysis_months": [1, 2, 3, 4],
            "allowed_order_period_days": [7, 14, 21, 30]
        }
    }

    with duckdb.connect(":memory:") as con:

        con.execute("""
            CREATE TABLE sku_parameters (
                sku VARCHAR,
                analysis_months INTEGER,
                order_schedule VARCHAR,
                extra_stock_days INTEGER,
                liquidity_group VARCHAR
            )
        """)

        con.execute("""
            INSERT INTO sku_parameters VALUES
                ('SKU_A', 2, '14 - MON', 4, 'AAX'),
                ('SKU_B', 12, '14 - MON', 4, 'AAY'),
                ('SKU_C', 2, NULL, 4, 'AAZ'),
                ('SKU_D', 2, '7 - MON', 4, 'BBX'),
                ('SKU_E', 3, '21 - FRI', 5, 'BBY'),
                ('SKU_F', 2, '14 - MON', 4, 'BBZ'),
                ('SKU_G', 2, '14 - MON', -1, 'CCX'),
                ('SKU_H', 2, '5 - MON', 4, 'CCY'),
                ('SKU_I', 4, '30 - 21', 0, 'CCZ')
        """)

        con.execute("""
            CREATE TABLE sales_history (
                sku VARCHAR,
                warehouse_id INTEGER,
                date DATE,
                sales BIGINT,
                stock BIGINT,
                reserved BIGINT
            )
        """)

        con.execute("""
            INSERT INTO sales_history VALUES
                ('SKU_A', 1, '2026-12-01', 5, 20, 3),
                ('SKU_A', 1, '2026-12-03', 2, 18, 2),
                ('SKU_A', 2, '2026-12-02', 3, 10, 1),
                ('SKU_A', 3, '2026-12-03', 7, 30, 0),
                ('SKU_A', NULL, '2026-12-03', 1, 2, 0),
                ('SKU_B', 1, '2026-12-03', 1, 5, 0),
                ('SKU_C', 1, '2026-12-03', 1, 5, 0),
                ('SKU_D', 3, '2026-12-03', 1, 5, 0),
                ('SKU_E', 2, '2026-12-03', 2, 8, 1),
                ('SKU_G', 1, '2026-12-03', 1, 5, 0),
                ('SKU_H', 1, '2026-12-03', 1, 5, 0),
                ('SKU_I', 1, '2026-12-03', 0, 5, 0)
        """)

        create_working_views(con, config)

        yield con


def test_sku_selection(prepared_database):
    rows = prepared_database.execute("""
        SELECT sku
        FROM working_sku
        ORDER BY sku
    """).fetchall()

    assert rows == [
        ("SKU_A",),
        ("SKU_E",),
        ("SKU_I",)
    ]


def test_sku_uniqueness(prepared_database):
    rows = prepared_database.execute("""
        SELECT COUNT(*), COUNT(DISTINCT sku)
        FROM working_sku
    """).fetchall()

    assert rows == [(3, 3)]


def test_warehouse_filter(prepared_database):
    rows = prepared_database.execute("""
        SELECT DISTINCT warehouse_id
        FROM working_history
        ORDER BY warehouse_id
    """).fetchall()

    assert rows == [(1,), (2,)]


def test_free_stock(prepared_database):
    rows = prepared_database.execute("""
        SELECT free_stock
        FROM working_history
        WHERE sku = 'SKU_A'
          AND warehouse_id = 1
          AND date = DATE '2026-12-01'
    """).fetchall()

    assert rows == [(17,)]


def test_coverage_horizon(prepared_database):
    rows = prepared_database.execute("""
        SELECT sku, horizon_days
        FROM working_sku
        ORDER BY sku
    """).fetchall()

    assert rows == [
        ("SKU_A", 18),
        ("SKU_E", 26),
        ("SKU_I", 30)
    ]


def test_xyz_extraction(prepared_database):
    rows = prepared_database.execute("""
        SELECT sku, xyz
        FROM working_sku
        ORDER BY sku
    """).fetchall()

    assert rows == [
        ("SKU_A", "X"),
        ("SKU_E", "Y"),
        ("SKU_I", "Z")
    ]


def test_main_history_flag(prepared_database):
    rows = prepared_database.execute("""
        SELECT sku, has_main_history
        FROM working_sku
        ORDER BY sku
    """).fetchall()

    assert rows == [
        ("SKU_A", True),
        ("SKU_E", False),
        ("SKU_I", True)
    ]


def test_main_warehouse_flag(prepared_database):
    rows = prepared_database.execute("""
        SELECT DISTINCT warehouse_id, is_main
        FROM working_history
        ORDER BY warehouse_id
    """).fetchall()

    assert rows == [
        (1, True),
        (2, False)
    ]


def test_no_sales_sku_preserved(prepared_database):
    rows = prepared_database.execute("""
        SELECT sku, last_sale_date
        FROM working_sku
        WHERE sku = 'SKU_I'
    """).fetchall()

    assert rows == [("SKU_I", None)]


def test_working_history_size(prepared_database):
    rows = prepared_database.execute("""
        SELECT COUNT(*)
        FROM working_history
    """).fetchall()

    assert rows == [(5,)]


def test_raw_data_preserved(prepared_database):
    history = prepared_database.execute("""
        SELECT COUNT(*)
        FROM sales_history
    """).fetchall()

    parameters = prepared_database.execute("""
        SELECT COUNT(*)
        FROM sku_parameters
    """).fetchall()

    assert history == [(12,)]
    assert parameters == [(9,)]


def test_future_history_excluded(prepared_database):
    con = prepared_database

    con.execute("""
        INSERT INTO sales_history VALUES
            ('SKU_A', 1, '2026-12-04', 100, 200, 0)
    """)

    rows = con.execute("""
        SELECT COUNT(*)
        FROM working_history
        WHERE date > DATE '2026-12-03'
    """).fetchall()

    assert rows == [(0,)]

    rows = con.execute("""
        SELECT CAST(last_sale_date AS VARCHAR)
        FROM working_sku
        WHERE sku = 'SKU_A'
    """).fetchall()

    assert rows == [("2026-12-03",)]


def test_future_only_sku_excluded(prepared_database):
    con = prepared_database

    con.execute("""
        INSERT INTO sku_parameters VALUES
            ('SKU_J', 2, '14 - MON', 4, 'AAX')
    """)

    con.execute("""
        INSERT INTO sales_history VALUES
            ('SKU_J', 1, '2026-12-04', 5, 20, 0)
    """)

    rows = con.execute("""
        SELECT COUNT(*)
        FROM working_sku
        WHERE sku = 'SKU_J'
    """).fetchall()

    assert rows == [(0,)]
