import duckdb
import pandas as pd
import pytest

from src.march_economic_experiment import (
    experiment_policy, financial_inputs, invert_minimum, potential_profit
)
from src.stock_correction import Policy


def test_policy_only_changes_deadband():
    config = {"stock_correction": {"deadband_pp": 4, "increase_step_pp": 2}}
    baseline = Policy.from_config(config)
    experiment = experiment_policy(config)
    assert baseline.deadband_pp == 4
    assert vars(experiment) == {**vars(baseline), "deadband_pp": 1.0}


@pytest.mark.parametrize("us2,expected", [(70,1), (85,3), (90,3), (99,5)])
def test_minimum_integer_stock(us2, expected):
    curve = {1:70, 2:80, 3:90, 4:90, 5:99}
    assert invert_minimum(curve.__getitem__, us2, 5) == expected


def test_unreachable_us2():
    with pytest.raises(ValueError, match="unreachable_us2"):
        invert_minimum(lambda q: 80+q, 99, 5)


def test_invalid_stock_range():
    with pytest.raises(ValueError, match="invalid_stock_range"):
        invert_minimum(lambda q: 0, 90, 0)


def test_financial_queries_use_snapshot_and_matching_scope(tmp_path):
    path=tmp_path/"sales.csv"
    path.write_text("Склад;Артикул;Дата;Кол-во;Цена закупки;Прибыль\n"
                    "1;A;2026-12-01;2;10;6\n"
                    "2;A;2026-12-02;1;11;4\n"
                    "1;A;2026-12-03;0;0;0\n"
                    "1;A;2026-12-05;1;100;20\n", encoding="utf-8")
    keys=pd.DataFrame([dict(sku="A",warehouse_id="1",history_end="2026-12-04",
                           observed_sales=3,estimated_lost_sales=3,feedback_days=4)])
    with duckdb.connect() as con:
        con.execute("""CREATE TABLE sales_history AS SELECT * FROM (VALUES
            ('A',1,DATE '2026-12-03',5),('A',1,DATE '2026-12-05',11))
            AS t(sku,warehouse_id,date,stock)""")
        con.execute("""CREATE TABLE working_history AS SELECT * FROM
            (VALUES ('A',1),('A',2)) AS t(sku,warehouse_id)""")
        prices=financial_inputs(con,keys,path)
        profit=potential_profit(con,keys,path)
    assert prices.purchase_price.item()==10
    assert prices.physical_stock.item()==5
    assert profit.profit_per_unit.item()==pytest.approx(10/3)
    assert profit.estimated_lost_profit.item()==pytest.approx(10)
    assert profit.annual_lost_profit.item()==pytest.approx(912.5)
