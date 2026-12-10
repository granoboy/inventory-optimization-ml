from datetime import date
import numpy as np
import pandas as pd
import pytest

from src.stock_correction import (
    Policy, seasonal_context, outside_support, decide, recommendations,
    predict_targets, load_applied_log, reference_bounds
)
from src.curve_training_data import HISTORY_FEATURES, MODEL_FEATURES

END = pd.Timestamp("2026-12-04")
START = END+pd.Timedelta(days=1)
P = Policy()


def row(**overrides):
    r=dict(sku="A",warehouse_id=78,xyz="X",input_status="ready_for_prediction",
        current_us2=90.,target_otz=10,estimated_actual_us2=85.,
        estimated_lost_sales=3.,shortage_days=3,feedback_days=90,
        min_free_stock=0.,mean_free_stock=5.,current_free_stock=2.,
        above_target_pct=0.,history_end=END,horizon_days=11,
        prediction_status="predicted",predicted_target_us2=96.5,
        predicted_previous_us2=94.)
    r.update(overrides)
    return r


def test_increase_limited():
    assert decide(row(),P)==("increase","confirmed_deficit_and_ml_higher",92.)


def test_decrease_direct():
    r=row(current_us2=97,estimated_actual_us2=99,
          min_free_stock=12,mean_free_stock=15,current_free_stock=20,
          above_target_pct=100,predicted_target_us2=90.67,predicted_previous_us2=87)
    assert decide(r,P)==("decrease","persistent_excess_and_ml_lower",90.6)


def test_healthy_not_changed():
    assert decide(row(estimated_actual_us2=100,shortage_days=0,estimated_lost_sales=0),P)[0]=="hold"


def test_deadband():
    assert decide(row(predicted_target_us2=92.,predicted_previous_us2=91.),P)[1]=="within_deadband"


def test_conflicting_signals():
    assert decide(row(min_free_stock=12),P)[1]=="conflicting_stock_and_service_signals"


def test_model_direction_conflict():
    assert decide(row(current_us2=98),P)[1]=="within_deadband"
    assert decide(row(current_us2=98,predicted_target_us2=91.,predicted_previous_us2=90.),P)[0]=="review"


@pytest.mark.parametrize("changes,reason",[
    ({"input_status":"insufficient_history"},"insufficient_history"),
    ({"prediction_status":"outside_development_range"},"outside_development_range"),
    ({"current_us2":60},"current_us2_outside_validated_range"),
    ({"predicted_target_us2":99.99},"target_us2_outside_validated_range"),
    ({"predicted_target_us2":96.52,"predicted_previous_us2":96.51},"unresolved_integer_stock_step"),
])
def test_blocked_or_review(changes,reason):
    r=row(**changes)
    a,why,q=decide(r,P)
    assert a in ("blocked","review") and why==reason and q==r["current_us2"]


def test_post_change_wait():
    assert decide(row(),P,{"applied_date":END-pd.Timedelta(days=89),"applied_us2":90})[1]=="waiting_for_post_change_history"
    assert decide(row(),P,{"applied_date":END-pd.Timedelta(days=90),"applied_us2":90})[0]=="increase"
    assert decide(row(),P,{"applied_date":END-pd.Timedelta(days=90),"applied_us2":95})[1]=="setting_changed_since_logged_application"


def test_seasonal_context_actual_calendar():
    r,c=seasonal_context(row(horizon_days=4,daily_mean=2.),{49:.5,50:1.},START)
    np.testing.assert_array_equal(c,[.5,.5,1.,1.])
    assert r["expected_horizon_demand"]==6
    assert r["forecast_end"]==START+pd.Timedelta(days=3)
    assert r["future_coefficient_mean"]==.75


def test_outside_support():
    assert outside_support({"a":2,"xyz":"X"},{"a":(0,1)},{"X"})=="a"
    assert outside_support({"a":1,"xyz":"Z"},{"a":(0,1)},{"X"})=="xyz"


def test_prediction_batches_and_blocking(monkeypatch):
    x=row(horizon_days=3)
    inputs=pd.DataFrame([{k:v for k,v in x.items() if not k.startswith("predicted_") and k!="prediction_status"}])
    feat={k:1. for k in HISTORY_FEATURES}
    feat.update(sku="A",warehouse_id=78,daily_mean=1.,horizon_days=3)
    features=pd.DataFrame([feat])
    history=pd.DataFrame({"sku":["A","A"],"warehouse_id":[78,78],"series_index":[1,2],"normalized_sales":[0.,2.]})
    profiles=pd.DataFrame({"sku":["A","A"],"warehouse_id":[78,78],"week_number":[49,50],"effective_coefficient":[1.,1.]})
    bounds={k:(0.,100.) for k in HISTORY_FEATURES+["target_coverage_ratio"]}
    def fake(model, frame):
        assert frame.target_otz.tolist()==[9,10]
        assert frame.target_coverage_ratio.tolist()==[3.,10/3]
        return np.array([94.,96.5])
    monkeypatch.setattr("src.stock_correction.predict_hybrid",fake)
    res=predict_targets(inputs,features,history,profiles,None,bounds,{"X"},START)
    assert res.prediction_status.iloc[0]=="predicted"
    assert res.predicted_target_us2.iloc[0]==96.5
    report=recommendations(inputs,res,P,{})
    assert report.action.iloc[0]=="increase"
    bounds["future_coefficient_mean"]=(1.1,2)
    res=predict_targets(inputs,features,history,profiles,None,bounds,{"X"},START)
    assert res.prediction_status.iloc[0]=="outside_development_range"
    assert res.outside_fields.iloc[0]=="future_coefficient_mean"


def test_log_validation(tmp_path):
    p=tmp_path/"log.csv"
    assert load_applied_log(p,END)=={}
    p.write_text("sku,warehouse_id,applied_date,applied_us2\nA,78,2026-12-01,90\n",encoding="utf-8")
    assert load_applied_log(p,END)[("A",78)]["applied_us2"]==90
    p.write_text("sku,warehouse_id,applied_date,applied_us2\nA,78,2027-01-01,90\n",encoding="utf-8")
    with pytest.raises(ValueError): load_applied_log(p,END)


def test_deficit_when_current_setting_is_achieved():
    assert decide(row(estimated_actual_us2=90.),P)[0]=="increase"


def test_invalid_feedback_blocks():
    assert decide(row(above_target_pct=np.nan),P)[1]=="invalid_feedback"


def test_real_frozen_hybrid_inference(monkeypatch):
    from catboost import CatBoostRegressor
    from src.stock_correction import predict_hybrid
    columns=MODEL_FEATURES+["bootstrap_us2"]
    train=pd.DataFrame({c:[1.,1.,1.,1.] for c in columns})
    train["xyz"]=["X"]*4
    train["target_coverage_ratio"]=[0.,1.,2.,3.]
    train["bootstrap_us2"]=[0.,70.,90.,99.]
    m=CatBoostRegressor(iterations=5, depth=2, verbose=False,
        allow_writing_files=False, thread_count=1,
        monotone_constraints={"target_coverage_ratio":1,"bootstrap_us2":1})
    m.fit(train,[0,70,90,99],cat_features=["xyz"])
    frame=train.rename(columns={"bootstrap_us2":"empirical_bootstrap"})
    frame["target_otz"]=[0,1,2,3]
    pred=predict_hybrid(m,frame)
    assert pred[0]==0 and (np.diff(pred)>=-1e-8).all()
