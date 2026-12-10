from datetime import date

import duckdb
import pandas as pd
import pytest
from openpyxl import Workbook

from src.data_loader import PARAMETER_COLUMNS
from src.current_service_inputs import (
    SERVICE_HEADER, KEYS, MODEL_FIELDS, parse_service,
    read_service_workbook, match_working_parameters, create_inputs,
)


@pytest.mark.parametrize("value,fmt,expected",[
    (95,"General",(95.0,"ready")),
    (0.95,"0.00%",(95.0,"ready")),
    ("98,5%","General",(98.5,"ready")),
    (0.95,"General",(None,"ambiguous_service_units")),
    (101,"General",(None,"invalid_service")),
    ("abc","General",(None,"invalid_service")),
    (None,"General",(None,"missing_service")),
    (False,"General",(None,"invalid_service")),
])
def test_service_units(value,fmt,expected):
    assert parse_service(value,fmt)==expected


def settings(sku="A"):
    return dict(sku=sku,warehouse_name="DC",warehouse_id=78,
                include_child_sales="Да+Свои",actual_period_days=150,
                min_sales_days=3,extra_stock_days=4,order_schedule="7 - ПН",
                weekly_seasonality="1,"*52+"1",analysis_months=2,
                shortage_threshold_pct=50,outlier_filter_pct=2,
                restore_demand="Да",liquidity_group="AAX")


def test_workbook_header_and_percent_format(tmp_path):
    p=tmp_path/"parameters.xlsx"
    w=Workbook(); sheet=w.active; sheet.title="Sheet1"
    inverse={v:k for k,v in PARAMETER_COLUMNS.items()}
    keys=list(reversed(KEYS+MODEL_FIELDS))
    sheet.append([SERVICE_HEADER]+[inverse[k] for k in keys])
    a=settings()
    sheet.append([.95]+[a[k] for k in keys])
    sheet["A2"].number_format="0.0%"
    sheet.append([None]+[settings("B")[k] for k in keys])
    w.save(p)
    frame=read_service_workbook(p)
    assert frame.loc[0,"current_us2"]==95
    assert frame.loc[1,"service_status"]=="missing_service"


def test_match_and_changed_settings():
    baseline=pd.DataFrame([settings(s) for s in ("A","B","C")])
    fresh=pd.DataFrame([dict(settings("B"),extra_stock_days=9,current_us2=92,service_status="ready"),
                        dict(settings("A"),current_us2=95,service_status="ready")])
    m=match_working_parameters(baseline,fresh)
    assert m.parameter_status.tolist()==["ready","snapshot_mismatch","missing_parameter"]
    assert m.changed_fields.tolist()==["","extra_stock_days",""]


def test_duplicate_rejected():
    b=pd.DataFrame([settings()])
    f=pd.DataFrame([dict(settings(),current_us2=95,service_status="ready")]*2)
    with pytest.raises(ValueError,match="Duplicate"):
        match_working_parameters(b,f)


def test_create_inputs_keeps_all_keys_and_blocks_reserve():
    c=duckdb.connect()
    c.execute("""
        CREATE TABLE working_sku(sku VARCHAR, warehouse_id INTEGER,
            warehouse_name VARCHAR, xyz VARCHAR, horizon_days INTEGER,
            order_period_days INTEGER, extra_stock_days INTEGER);
        INSERT INTO working_sku VALUES ('A',78,'DC','X',11,7,4),
            ('B',78,'DC','Y',11,7,4),('C',78,'DC','Z',11,7,4);
        CREATE TABLE sku_independent_targets AS SELECT sku,warehouse_id,
            DATE '2026-12-04' AS origin, horizon_days AS h, 'ready' AS target_status,
            55 AS target_lookback_days, 25 AS usable_windows,
            10 AS target_mean_max FROM working_sku;
        CREATE TABLE sku_independent_effectiveness AS SELECT sku,warehouse_id,
            DATE '2026-12-04' AS history_end,'ready' AS feedback_status,
            95.0 AS estimated_actual_us2,2 AS estimated_lost_sales,
            38 AS observed_sales,2 AS shortage_days,90 AS feedback_days,
            1 AS min_free_stock,7 AS mean_free_stock,9 AS current_free_stock,
            25.0 AS above_mean_max_pct FROM working_sku;
        CREATE TABLE sku_curve_features AS SELECT sku,warehouse_id,
            CASE WHEN sku='B' THEN 'reserve' ELSE 'candidate' END AS report_status,
            sku<>'B' AS is_report_candidate FROM working_sku WHERE sku<>'C';
    """)
    match=pd.DataFrame([
        dict(sku=s,warehouse_id=78,warehouse_name="DC",current_us2=95.,
             parameter_status="ready",changed_fields="") for s in "ABC"])
    create_inputs(c,match,"mean_max",date(2026,12,4))
    assert c.execute("SELECT sku,input_status FROM sku_correction_inputs ORDER BY sku").fetchall()==[
        ("A","ready_for_prediction"),("B","outside_main_model_pool"),("C","outside_main_model_pool")]
    c.execute("UPDATE sku_independent_targets SET origin=DATE '2026-12-03' WHERE sku='A'")
    create_inputs(c,match,"mean_max",date(2026,12,4))
    assert c.execute("SELECT input_status FROM sku_correction_inputs WHERE sku='A'").fetchone()[0]=="assessment_snapshot_mismatch"
    c.close()


@pytest.mark.parametrize("value,fmt,units,expected",[
    (0.95,"General","fraction",(95.0,"ready")),
    (1,"General","fraction",(100.0,"ready")),
    (0,"General","fraction",(0.0,"ready")),
    ("0,97","General","fraction",(97.0,"ready")),
    (95,"General","fraction",(None,"invalid_service_units")),
    (0.95,"0.00%","fraction",(95.0,"ready")),
    ("98,5%","General","fraction",(98.5,"ready")),
    (0.95,"General","percentage_points",(0.95,"ready")),
])
def test_explicit_units(value,fmt,units,expected):
    assert parse_service(value,fmt,units)==expected


def test_unformatted_fraction_workbook(tmp_path):
    p=tmp_path/"fraction.xlsx"
    w=Workbook(); sheet=w.active; sheet.title="Sheet1"
    inverse={v:k for k,v in PARAMETER_COLUMNS.items()}
    keys=KEYS+MODEL_FIELDS
    sheet.append([SERVICE_HEADER]+[inverse[k] for k in keys])
    a=settings()
    sheet.append([0.95]+[a[k] for k in keys])
    w.save(p)
    assert read_service_workbook(p).loc[0,"service_status"]=="ambiguous_service_units"
    assert read_service_workbook(p,"fraction").loc[0,"current_us2"]==95
