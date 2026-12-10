"""Frozen-snapshot decision support: independent target -> configured US2.

Only a private recommendation report is produced; never writes to FN or retrains.
"""
import hashlib
import json
import math
import time
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from .data_loader import ROOT, load_config
from .curve_training_data import HISTORY_FEATURES, MODEL_FEATURES, CURVE_KEYS
from .curve_model_experiment import stable_seed, simulated_service
from .curve_hybrid_experiment import simulate_demand, predict_hybrid

PRIMARY = "hybrid_operating"
KEY = ["sku", "warehouse_id"]
EPS = 1e-8


@dataclass(frozen=True)
class Policy:
    min_us2: float = 70.0
    max_us2: float = 99.0
    deadband_pp: float = 4.0
    deficit_gap_pp: float = 2.0
    increase_step_pp: float = 2.0
    excess_days_pct: float = 80.0

    @classmethod
    def from_config(cls, config):
        opt = config.get("optimization", {})
        settings = config.get("stock_correction", {})
        p = cls(float(opt.get("us2_min", 70)), float(opt.get("us2_max", 99)),
                **{k: float(settings[k]) for k in (
                    "deadband_pp", "deficit_gap_pp", "increase_step_pp", "excess_days_pct")
                   if k in settings})
        if (not all(math.isfinite(v) for v in vars(p).values())
                or not 70 <= p.min_us2 < p.max_us2 <= 99
                or min(p.deadband_pp, p.deficit_gap_pp, p.increase_step_pp) <= 0
                or not 0 < p.excess_days_pct <= 100):
            raise ValueError("Invalid correction policy")
        return p


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_model(bundle, history_end):
    from catboost import CatBoostRegressor
    manifest_path = bundle/"manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_file = PRIMARY+".cbm"
    if (manifest["primary_method"] != PRIMARY
            or manifest["model_features"] != MODEL_FEATURES
            or pd.Timestamp(manifest["history_end"]) != pd.Timestamp(history_end)
            or len(set(manifest["development_skus"])) != 372):
        raise ValueError("Incompatible frozen model or snapshot")
    if sha(bundle/model_file) != manifest["files"][model_file]:
        raise ValueError("Frozen model hash mismatch")
    model = CatBoostRegressor()
    model.load_model(str(bundle/model_file))
    if model.feature_names_ != MODEL_FEATURES+["bootstrap_us2"]:
        raise ValueError("Frozen model input names do not match")
    return model, manifest, sha(manifest_path)


def reference_bounds(features, training, manifest):
    dev = features.loc[features.sku.isin(manifest["development_skus"])].copy()
    if (dev.sku.duplicated().any()
            or set(dev.sku) != set(manifest["development_skus"])
            or not pd.to_datetime(dev.forecast_start).eq(pd.Timestamp(manifest["forecast_start"])).all()):
        raise ValueError("Frozen development feature context not available")
    if (training.empty or not set(training.sku)<=set(dev.sku)
            or not pd.to_datetime(training.forecast_start).eq(pd.Timestamp(manifest["forecast_start"])).all()
            or not np.isfinite(training.target_coverage_ratio).all()
            or (training.target_coverage_ratio < 0).any()):
        raise ValueError("Original training feature support invalid")
    b = {}
    for c in HISTORY_FEATURES:
        values = dev[c].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite development feature: {c}")
        b[c] = (float(values.min()),float(values.max()))
    # Original 183 curve points provide a conservative bound for stock ratio.
    b["target_coverage_ratio"]=(0.,float(training.target_coverage_ratio.max()))
    return b, set(dev.xyz)


def seasonal_context(row, profile, start):
    h = int(row["horizon_days"])
    dates = pd.date_range(start, periods=h)
    c = np.array([profile.get(d.isocalendar().week, np.nan) for d in dates], dtype=float)
    if not np.isfinite(c).all() or (c<0).any() or c.sum()<=0:
        raise ValueError("Invalid or zero future seasonal coefficients")
    mean = float(c.mean())
    daily = float(row["daily_mean"])
    if not math.isfinite(daily) or daily<=0:
        raise ValueError("Invalid normalized historical demand")
    q = float(row["target_otz"])
    if not math.isfinite(q) or q<=0 or q!=math.floor(q):
        raise ValueError("Invalid target stock")
    result = dict(row)
    result.update(forecast_start=dates[0],forecast_end=dates[-1],
                  future_coefficient_mean=mean,
                  future_coefficient_cv=float(c.std()/mean),
                  expected_horizon_demand=daily*float(c.sum()))
    result["target_coverage_ratio"]=q/result["expected_horizon_demand"]
    return result,c


def outside_support(row, bounds, xyz):
    bad=[]
    for c,(lo,hi) in bounds.items():
        v=float(row[c])
        tol=1e-7*max(1.,abs(lo),abs(hi))
        if not math.isfinite(v) or v<lo-tol or v>hi+tol:
            bad.append(c)
    if row["xyz"] not in xyz:
        bad.append("xyz")
    return ",".join(bad)


def predict_targets(inputs, features, history, profiles, model, bounds, xyz, start):
    ready=inputs.loc[inputs.input_status.eq("ready_for_prediction")].copy()
    ctx=ready.merge(features[KEY+HISTORY_FEATURES+["daily_mean"]].drop(
        columns=["horizon_days"]), on=KEY, how="left", validate="one_to_one")
    hist={key:g.sort_values("series_index").normalized_sales.dropna().to_numpy(float)
          for key,g in history.groupby(KEY,sort=False)}
    prof={key:dict(zip(g.week_number,g.effective_coefficient))
          for key,g in profiles.groupby(KEY,sort=False)}
    diag=[]; points=[]
    for row in ctx.to_dict("records"):
        key=tuple(row[k] for k in KEY)
        d=dict(zip(KEY,key),prediction_status="invalid_context",outside_fields="",
               forecast_start=pd.Timestamp(start),
               forecast_end=pd.Timestamp(start)+pd.Timedelta(days=int(row["horizon_days"])-1),
               operating_expected_demand=None,operating_seasonal_mean=None,
               operating_seasonal_cv=None,target_coverage_ratio=None,
               predicted_target_us2=None,predicted_previous_us2=None)
        diag.append(d)
        try:
            if key not in prof or key not in hist:
                continue
            r,c=seasonal_context(row,prof[key],start)
            d.update(operating_expected_demand=r["expected_horizon_demand"],
                     operating_seasonal_mean=r["future_coefficient_mean"],
                     operating_seasonal_cv=r["future_coefficient_cv"],
                     target_coverage_ratio=r["target_coverage_ratio"])
            x=hist[key]
            if not len(x) or not np.isclose(x.mean(),r["daily_mean"],rtol=1e-7,atol=1e-9):
                continue
            bad=outside_support(r,bounds,xyz)
            if bad:
                d.update(prediction_status="outside_development_range",outside_fields=bad)
                continue
            q=int(r["target_otz"])
            seed=stable_seed(tuple(r[k] for k in CURVE_KEYS))
            samples=simulate_demand(x,c,seed)
            service=simulated_service(samples,[q-1,q])
            for i,stock in enumerate((q-1,q)):
                point={k:r[k] for k in MODEL_FEATURES+KEY}
                point.update(target_otz=stock,
                             target_coverage_ratio=stock/r["expected_horizon_demand"],
                             empirical_bootstrap=float(service[i]),
                             diag_index=len(diag)-1,point_index=i)
                points.append(point)
            d["prediction_status"]="predicted"
        except (ValueError,TypeError,KeyError,OverflowError):
            # Invalid individual context is a blocked case, not a guessed prediction.
            d["prediction_status"]="invalid_context"
    if points:
        frame=pd.DataFrame(points)
        pred=np.asarray(predict_hybrid(model,frame),float).reshape(-1,2)
        for i,(lo,hi) in zip(frame.diag_index.to_numpy()[::2],pred):
            d=diag[i]
            if not np.isfinite([lo,hi]).all() or lo>hi+EPS:
                d["prediction_status"]="invalid_prediction"
            else:
                d.update(predicted_previous_us2=float(lo),predicted_target_us2=float(hi))
    columns=KEY+["prediction_status","outside_fields","forecast_start","forecast_end",
                 "operating_expected_demand","operating_seasonal_mean","operating_seasonal_cv",
                 "target_coverage_ratio","predicted_target_us2","predicted_previous_us2"]
    return pd.DataFrame(diag,columns=columns)


def load_applied_log(path, end):
    """Optional operator-maintained log; never assume a recommendation was applied."""
    if not path.exists():
        return {}
    log=pd.read_csv(path,dtype={"sku":str})
    required=set(KEY+["applied_date","applied_us2"])
    if not required<=set(log.columns):
        raise ValueError("Applied log missing required columns")
    log["applied_date"]=pd.to_datetime(log.applied_date,errors="raise").dt.normalize()
    log["applied_us2"]=pd.to_numeric(log.applied_us2,errors="raise")
    log["warehouse_id"]=pd.to_numeric(log.warehouse_id,errors="raise")
    if (log[list(required)].isna().any().any()
            or not np.isfinite(log.applied_us2).all()
            or not log.applied_us2.between(0,100).all()
            or not np.isfinite(log.warehouse_id).all()
            or (log.warehouse_id%1!=0).any()
            or (log.applied_date>pd.Timestamp(end)).any()
            or log.duplicated(KEY+["applied_date"]).any()):
        raise ValueError("Invalid applied correction log or future date")
    log=log.sort_values("applied_date").drop_duplicates(KEY,keep="last")
    return {tuple(r[k] for k in KEY):r for r in log.to_dict("records")}


def decide(row, policy, last=None):
    """Returns action, reason and proposed setting (no live apply)."""
    current=row.get("current_us2")
    def hold(reason, action="hold"):
        return action,reason,current
    if row["input_status"]!="ready_for_prediction":
        return hold(row["input_status"],"blocked")
    if row.get("prediction_status")!="predicted":
        return hold(row.get("prediction_status") or "missing_prediction","blocked")
    if current is None or pd.isna(current) or not policy.min_us2-EPS<=current<=policy.max_us2+EPS:
        return hold("current_us2_outside_validated_range","blocked")
    if last:
        if not math.isclose(current,float(last["applied_us2"]),abs_tol=0.05,rel_tol=0):
            return hold("setting_changed_since_logged_application","review")
        elapsed=(pd.Timestamp(row["history_end"])-pd.Timestamp(last["applied_date"])).days
        # All feedback days must be post-change, as well as a replenishment horizon.
        if elapsed<max(int(row["horizon_days"]),int(row["feedback_days"])):
            return hold("waiting_for_post_change_history","blocked")
    target=float(row["predicted_target_us2"])
    prior=float(row["predicted_previous_us2"])
    if not math.isfinite(target) or not math.isfinite(prior) or prior>target+EPS:
        return hold("invalid_prediction","blocked")
    # Do not clip unsupported predictions into the validated interval.
    if not policy.min_us2-EPS<=target<=policy.max_us2+EPS:
        return hold("target_us2_outside_validated_range","review")
    # The largest tenth of a percentage point not exceeding F(q) is a feasible
    # approximate setting for stock q only if it is strictly above F(q-1).
    proposed=math.floor((target+EPS)*10)/10
    if proposed<=prior+EPS or proposed<policy.min_us2-EPS:
        return hold("unresolved_integer_stock_step","review")
    signals=["estimated_actual_us2","shortage_days","estimated_lost_sales",
             "min_free_stock","mean_free_stock","current_free_stock","above_target_pct"]
    if any(pd.isna(row[k]) or not math.isfinite(float(row[k])) for k in signals):
        return hold("invalid_feedback","blocked")
    actual=float(row["estimated_actual_us2"])
    if not 0<=actual<=100 or not 0<=row["above_target_pct"]<=100:
        return hold("invalid_feedback","blocked")
    # Compare achieved service with the independently derived business target,
    # not merely with the old chosen service setting.
    deficit=(proposed-actual>=policy.deficit_gap_pp-EPS
             and row["shortage_days"]>0 and row["estimated_lost_sales"]>0)
    excess=(row["min_free_stock"]>row["target_otz"] or
            (row["above_target_pct"]>=policy.excess_days_pct
             and row["mean_free_stock"]>row["target_otz"]
             and row["current_free_stock"]>row["target_otz"]))
    delta=proposed-current
    if deficit and excess:
        return hold("conflicting_stock_and_service_signals","review")
    if abs(delta)<policy.deadband_pp-EPS:
        return hold("within_deadband")
    if delta>0 and deficit:
        out=min(proposed,current+policy.increase_step_pp)
        # no upward rounding that could violate the step cap
        return "increase","confirmed_deficit_and_ml_higher",math.floor((out+EPS)*10)/10
    if delta<0 and excess and not deficit:
        return "decrease","persistent_excess_and_ml_lower",proposed
    if deficit or excess:
        return hold("model_direction_conflicts_with_observed_signal","review")
    return hold("no_confirmed_inventory_problem")


def recommendations(inputs,pred,policy,log):
    result=inputs.merge(pred,on=KEY,how="left",validate="one_to_one")
    result["prediction_status"]=result.prediction_status.fillna("not_requested")
    rows=[decide(r,policy,log.get(tuple(r[k] for k in KEY)))
          for r in result.to_dict("records")]
    result[["action","reason","recommended_us2"]]=pd.DataFrame(rows,index=result.index)
    result["delta_us2_pp"]=result.recommended_us2-result.current_us2
    result["execution_status"]="recommendation_only"
    changed=result.action.isin(["increase","decrease"])
    if (not result.loc[changed,"recommended_us2"].between(policy.min_us2,policy.max_us2).all()
            or (result.loc[result.action.eq("increase"),"delta_us2_pp"]>policy.increase_step_pp+EPS).any()
            or (result.loc[result.action.eq("increase"),"delta_us2_pp"]<=0).any()
            or (result.loc[result.action.eq("decrease"),"delta_us2_pp"]>=0).any()
            or (result.loc[~changed,"delta_us2_pp"].dropna().abs()>EPS).any()):
        raise ValueError("Recommendation invariant failed")
    return result


def run():
    config=load_config()
    policy=Policy.from_config(config)
    end=pd.Timestamp(config["experiment"]["history_end_date"])
    start=pd.Timestamp(config["experiment"]["calculation_date"])
    if start!=end+pd.Timedelta(days=1):
        raise ValueError("Operational horizon must start after history")
    private=ROOT/"reports/private"
    bundle=private/"final_curve_models"
    model,manifest,manifest_hash=load_frozen_model(bundle,end)
    begin=time.perf_counter()
    with duckdb.connect(str(ROOT/config["paths"]["database"]),read_only=True) as con:
        inputs=con.execute("SELECT * FROM sku_correction_inputs ORDER BY sku,warehouse_id").df()
        expected=con.execute("""SELECT sku,warehouse_id FROM working_sku ORDER BY sku,warehouse_id""").df()
        if (inputs.duplicated(KEY).any() or not inputs[KEY].equals(expected)
                or not pd.to_datetime(inputs.history_end).eq(end).all()
                or not inputs.target_method.eq(config.get("stock_correction",{}).get("target_method","mean_max")).all()):
            raise ValueError("Correction inputs incomplete or stale; rerun current_service_inputs")
        features=con.execute("SELECT * FROM sku_curve_features").df()
        training=con.execute("""SELECT sku,forecast_start,target_coverage_ratio
            FROM curve_training_data""").df()
        bounds,xyz=reference_bounds(features,training,manifest)
        history=con.execute("""SELECT h.sku,h.warehouse_id,h.series_index,h.normalized_sales
            FROM seasonality_adjusted_demand_series h JOIN sku_correction_inputs i
            USING (sku,warehouse_id) WHERE i.input_status='ready_for_prediction'""").df()
        profiles=con.execute("""SELECT p.sku,p.warehouse_id,w.week_number,w.effective_coefficient
            FROM sku_seasonality_profiles p JOIN weekly_seasonality_profiles w USING (profile_id)
            JOIN sku_correction_inputs i USING (sku,warehouse_id)
            WHERE i.input_status='ready_for_prediction'""").df()
    if profiles.duplicated(KEY+["week_number"]).any() or history.duplicated(KEY+["series_index"]).any():
        raise ValueError("Duplicate model context rows")
    log_path=private/"us2_applied_changes.csv"
    log=load_applied_log(log_path,end)
    pred=predict_targets(inputs,features,history,profiles,model,bounds,xyz,start)
    result=recommendations(inputs,pred,policy,log)
    if sha(bundle/"manifest.json")!=manifest_hash or sha(bundle/(PRIMARY+".cbm"))!=manifest["files"][PRIMARY+".cbm"]:
        raise ValueError("Frozen model changed during inference")
    out=private/"stock_correction"
    out.mkdir(parents=True,exist_ok=True)
    file=out/"us2_recommendations.csv"
    result.to_csv(file,index=False)
    metadata=dict(history_end=str(end.date()),operational_start=str(start.date()),
        training_forecast_start=manifest["forecast_start"],primary_method=PRIMARY,
        model_manifest_sha256=manifest_hash,policy=vars(policy),bounds=bounds,
        target_method=str(inputs.target_method.iloc[0]),
        applied_log_present=log_path.exists(),automatic_application=False)
    (out/"run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("=== STOCK CORRECTION PROTOTYPE ===")
    print("History end:",end.date(),"Operational start:",start.date())
    print("Frozen forecast start:",manifest["forecast_start"],"Model:",PRIMARY)
    print("Working SKUs:",len(result),"Applied-log entries:",len(log))
    print("Policy:",vars(policy))
    print("\n=== PREDICTION COVERAGE ===")
    print(result.prediction_status.value_counts().to_string())
    print("\n=== OUTSIDE DEVELOPMENT SUPPORT ===")
    print(result.loc[result.prediction_status.eq("outside_development_range"),"outside_fields"]
          .str.split(",").explode().value_counts().to_string())
    print("\n=== DECISIONS ===")
    print(result.groupby(["action","reason"],dropna=False).size().to_string())
    print("\n=== CORRECTIONS BY XYZ ===")
    changes=result[result.action.isin(["increase","decrease"])]
    print(changes.groupby(["xyz","action"]).delta_us2_pp.agg(
        ["count","min","median","max"]).round(4).to_string())
    print("\n=== RECOMMENDATION INVARIANTS ===")
    print("Rows:",len(result),"Duplicate keys:",int(result.duplicated(KEY).sum()))
    print("FN writes: 0; models fitted: 0; control labels read: 0")
    print("Report:",file)
    print(f"Elapsed: {time.perf_counter()-begin:.2f} s")


if __name__=="__main__":
    run()
