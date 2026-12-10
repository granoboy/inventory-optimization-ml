"""Development-only comparison of operating-range weighting and fixed blends."""
import argparse
import time
import numpy as np
import pandas as pd

from .curve_training_data import CURVE_KEYS
from .curve_model_experiment import fit_catboost, predict_catboost, poisson_service, score_predictions
from .curve_hybrid_experiment import fit_hybrid, predict_hybrid, predict_distribution, cv_partitions
from .curve_learning_curve import fit_predict, enforce_curve_invariants
from .curve_extension_experiment import load_development

OPERATING_WEIGHT = .70
EXTENSION_MODELS = ["catboost", "ml_scale", "hybrid_catboost",
                    "catboost_operating", "hybrid_operating"]
BASELINES = ["poisson", "empirical_bootstrap"]
BLENDS = ["poisson_bootstrap_blend", "hybrid_bootstrap_blend"]
METHODS = BASELINES + EXTENSION_MODELS + BLENDS


def operating_weights(frame, share=OPERATING_WEIGHT):
    """Allocate the requested loss mass per curve to reference US2 in 70–99%."""
    if not 0 < share < 1:
        raise ValueError("Invalid working-range weight")
    if frame.empty or not frame.index.is_unique:
        raise ValueError("Invalid training rows")
    group = frame.groupby(CURVE_KEYS, sort=False)
    working = frame.target_us2.between(70, 99)
    size = group.target_us2.transform("size")
    count = working.groupby([frame[k] for k in CURVE_KEYS], sort=False).transform("sum")
    if (count.eq(0) | count.eq(size)).any():
        raise ValueError("Each development curve must have points inside and outside 70–99%")
    result = np.where(working, share/count, (1-share)/(size-count))
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("Nonpositive/invalid weight")
    return result


def predict_fold(tr, va, tm, vm, distributions):
    """Only training reference labels enter fitting or reweighting."""
    _, pred = fit_predict(tr, va, tm, vm, distributions)
    weighted = tr.copy()
    weighted["sample_weight"] = operating_weights(weighted)
    pred["catboost_operating"] = predict_catboost(fit_catboost(weighted), pred)
    pred["hybrid_operating"] = predict_hybrid(fit_hybrid(weighted), pred)
    pred["poisson_bootstrap_blend"] = .5*(pred.poisson+pred.empirical_bootstrap)
    pred["hybrid_bootstrap_blend"] = .5*(pred.hybrid_operating+pred.empirical_bootstrap)
    return pred


def run_cv_scope(frame, meta, distributions, membership, scope):
    if (not frame.index.is_unique or meta.sku.duplicated().any()
            or membership.sku.duplicated().any() or set(frame.sku)!=set(meta.sku)
            or set(frame.sku)!=set(membership.sku)):
        raise ValueError("Invalid development membership")
    original = set(membership.loc[membership.batch.eq(0),"sku"])
    extension = set(membership.loc[membership.batch.gt(0),"sku"])
    if scope == "original_fixed":
        fold_meta = meta.loc[meta.sku.isin(original)]
        extra = extension
    elif scope == "all_development":
        fold_meta = meta
        extra = set()
    else:
        raise ValueError("Unknown validation scope")
    chunks, assignments, diagnostics = [], [], []
    for fold, (train_ids, val_ids) in enumerate(cv_partitions(fold_meta), 1):
        train_ids = train_ids | extra
        if train_ids & val_ids:
            raise ValueError("SKU leakage")
        tr = frame.loc[frame.sku.isin(train_ids)].copy()
        va = frame.loc[frame.sku.isin(val_ids)].copy()
        tm = meta.loc[meta.sku.isin(train_ids)].copy()
        vm = meta.loc[meta.sku.isin(val_ids)].copy()
        pred = predict_fold(tr, va, tm, vm, distributions)
        for method in METHODS:
            d = enforce_curve_invariants(pred, method)
            diagnostics.append(dict(scope=scope, fold=fold, **d))
        chunks.append(pred.assign(fold=fold,scope=scope))
        assignments.extend(dict(scope=scope,fold=fold,sku=s,role=role)
            for role, ids in [("train",train_ids),("validation",val_ids)] for s in sorted(ids))
        print(f"{scope}, fold {fold}: train={len(train_ids)} validation={len(val_ids)}",flush=True)
    oof = pd.concat(chunks).sort_index()
    expected = frame.loc[frame.sku.isin(fold_meta.sku)].sort_index()
    if not oof.index.equals(expected.index):
        raise ValueError("Incomplete or overlapping OOF rows")
    return oof,pd.DataFrame(assignments),pd.DataFrame(diagnostics)


def compare(frame,meta,distributions,membership):
    frame=frame.copy()
    frame["poisson"]=poisson_service(frame.expected_horizon_demand,frame.target_otz)
    frame["empirical_bootstrap"]=predict_distribution(frame,distributions)
    metrics, oofs, assignments, diagnostics, strata = [],[],[],[],[]
    for scope in ("original_fixed","all_development"):
        oof, a, d = run_cv_scope(frame,meta,distributions,membership,scope)
        oof = oof.merge(membership[["sku","selection_strategy","batch"]],on="sku",validate="many_to_one")
        metrics.append(score_predictions(oof,METHODS).assign(scope=scope))
        for (strategy,group) in oof.groupby("selection_strategy"):
            strata.append(score_predictions(group,METHODS).assign(scope=scope,selection_strategy=strategy))
        oofs.append(oof)
        assignments.append(a)
        diagnostics.append(d)
    return dict(metrics=pd.concat(metrics,ignore_index=True),
        by_selection_strategy=pd.concat(strata,ignore_index=True),
        oof_predictions=pd.concat(oofs,ignore_index=True),
        assignments=pd.concat(assignments,ignore_index=True),
        monotonicity=pd.concat(diagnostics,ignore_index=True))


def run(missing_ranks):
    started=time.perf_counter()
    frame,meta,distributions,membership,_,_,private=load_development(missing_ranks)
    print("=== OPERATING-RANGE DEVELOPMENT EXPERIMENT ===")
    print("Development SKUs:",frame.sku.nunique(),"Independent control used: 0")
    print("Operating-range loss weight:",OPERATING_WEIGHT)
    results=compare(frame,meta,distributions,membership)
    print("\n=== OOF METRICS: US2 70–99%, EQUAL CURVE WEIGHTS ===")
    metrics=results["metrics"]
    print(metrics.loc[metrics.subset.eq("operating_70_99")].round(4).to_string(index=False))
    print("\n=== ALL-DEVELOPMENT OOF: RANDOM POPULATION EXTENSION ONLY ===")
    strata=results["by_selection_strategy"]
    print(strata.loc[strata.scope.eq("all_development") &
        strata.selection_strategy.eq("population") & strata.subset.eq("operating_70_99")].round(4).to_string(index=False))
    print("\n=== RAW MONOTONICITY ===")
    print(results["monotonicity"].groupby(["scope","method"]).agg(
        raw_reverse_steps=("raw_reverse_steps","sum"),
        max_correction_pp=("max_correction_pp","max")).round(8).to_string())
    out=private/"curve_operating_experiment"
    out.mkdir(parents=True,exist_ok=True)
    for name,value in results.items():
        value.to_csv(out/f"{name}.csv",index=False)
    print("\nSaved to reports/private/curve_operating_experiment/")
    print(f"Total elapsed: {time.perf_counter()-started:.2f} s")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missing-ranks",type=int,nargs="*",required=True)
    args=parser.parse_args()
    run(args.missing_ranks)
