"""Freeze models on development data; evaluate once on a fixed independent SKU control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from .curve_extension_experiment import canonical_dates, load_development
from .curve_operating_experiment import METHODS, OPERATING_WEIGHT, operating_weights
from .curve_training_data import CURVE_KEYS, MODEL_FEATURES, prepare_training_data
from .curve_model_experiment import (fit_catboost, predict_catboost, poisson_service,
                                    score_predictions, SEED)
from .curve_hybrid_experiment import (CONTEXT, fit_scale, fit_hybrid, predict_hybrid,
    scale_predictions, make_distributions, mean_map, predict_distribution)
from .curve_learning_curve import enforce_curve_invariants
from .forecast_curve_loader import identify_file, read_batch, read_report
from .development_extension import validate_snapshot

PRIMARY_METHOD = "hybrid_operating"
MODEL_NAMES = ("catboost", "ml_scale", "hybrid_catboost", "catboost_operating", PRIMARY_METHOD)
BUNDLE_DIR = "final_curve_models"
RESULT_DIR = "final_curve_control"
AMENDMENT_FILE = "final_control_amendment.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def control_selection(tasks, missing):
    """Replace unavailable primaries in fixed rank order, by next reserve in the same XYZ."""
    if (len(tasks)!=130 or tasks.sku.nunique()!=130 or tasks.sku.isna().any()
            or set(tasks.selection_rank)!=set(range(1,131))
            or set(tasks.xyz)!={"X","Y","Z"}):
        raise ValueError("Invalid frozen control list")
    if (not tasks.loc[tasks.selection_rank<=100,"role"].eq("primary").all()
            or not tasks.loc[tasks.selection_rank>100,"role"].eq("reserve").all()
            or tasks.duplicated(["xyz","role","stratum_order"]).any()
            or tasks.stratum_order.isna().any()):
        raise ValueError("Invalid control roles/order")
    missing=set(missing)
    if not missing<=set(tasks.selection_rank):
        raise ValueError("Unplanned missing rank")
    primary=tasks.loc[tasks.role.eq("primary")].sort_values("selection_rank")
    reserve=tasks.loc[tasks.role.eq("reserve") & ~tasks.selection_rank.isin(missing)]
    selected=[]; replacements=[]
    used=set()
    for task in primary.to_dict("records"):
        rank=int(task["selection_rank"])
        if rank not in missing:
            selected.append(dict(task,replaces_rank=None))
            continue
        choices=reserve.loc[reserve.xyz.eq(task["xyz"]) &
                           ~reserve.selection_rank.isin(used)].sort_values("stratum_order")
        if choices.empty:
            raise ValueError(f"No available reserve for XYZ {task['xyz']}")
        r=choices.iloc[0].to_dict()
        used.add(int(r["selection_rank"]))
        selected.append(dict(r,replaces_rank=rank))
        replacements.append(dict(missing_rank=rank,replacement_rank=int(r["selection_rank"]),xyz=task["xyz"]))
    result=pd.DataFrame(selected)
    if (len(result)!=100 or result.sku.nunique()!=100 or set(result.selection_rank)&missing
            or not result.xyz.value_counts().sort_index().equals(primary.xyz.value_counts().sort_index())):
        raise ValueError("Control selection invariant failed")
    return result,pd.DataFrame(replacements,columns=["missing_rank","replacement_rank","xyz"])


def file_inventory(directory,tasks,missing):
    """Inspect filenames only, not the contents of control reports."""
    lookup={int(row["selection_rank"]):row for row in tasks.to_dict("records")}
    found={}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower()!=".xlsx" or path.name.startswith("~$"):
            continue
        rank=identify_file(path,lookup)
        if rank in found:
            raise ValueError(f"Duplicate control report rank {rank}")
        found[rank]=path
    if set(found)!=set(lookup)-set(missing):
        raise ValueError("Control filenames do not match declared missing ranks")
    return found


def fit_models(frame,meta,distributions):
    train=frame.copy()
    train["empirical_bootstrap"]=predict_distribution(train,distributions)
    weighted=train.copy()
    weighted["sample_weight"]=operating_weights(weighted)
    models={
        "catboost":fit_catboost(train),
        "ml_scale":fit_scale(meta),
        "hybrid_catboost":fit_hybrid(train),
        "catboost_operating":fit_catboost(weighted),
        PRIMARY_METHOD:fit_hybrid(weighted),
    }
    bounds=[float(meta.log_mean_ratio.min()),float(meta.log_mean_ratio.max())]
    return models,bounds


def predict_models(frame,distributions,models,bounds):
    """Never use reference service levels or FN moments as prediction inputs."""
    result=frame.copy()
    result["poisson"]=poisson_service(result.expected_horizon_demand,result.target_otz)
    result["empirical_bootstrap"]=predict_distribution(result,distributions)
    for name in ("catboost","catboost_operating"):
        result[name]=predict_catboost(models[name],result)
    for name in ("hybrid_catboost",PRIMARY_METHOD):
        result[name]=predict_hybrid(models[name],result)
    context=result[CURVE_KEYS+CONTEXT].drop_duplicates()
    if context.duplicated(CURVE_KEYS).any():
        raise ValueError("Conflicting control context")
    ratio=scale_predictions(models["ml_scale"],pd.DataFrame({"log_mean_ratio":bounds}),context)
    result["ml_scale"]=predict_distribution(result,distributions,
        mean_map(context,context.expected_horizon_demand*ratio))
    result["poisson_bootstrap_blend"]=.5*(result.poisson+result.empirical_bootstrap)
    result["hybrid_bootstrap_blend"]=.5*(result[PRIMARY_METHOD]+result.empirical_bootstrap)
    diag=pd.DataFrame([enforce_curve_invariants(result,m) for m in METHODS])
    return result,diag


def bootstrap_mae(frame,draws=5000,seed=SEED):
    """Paired SKU bootstrap, stratified by XYZ; descriptive conditional intervals."""
    active=frame.loc[frame.target_us2.between(70,99)].copy()
    if active.empty:
        raise ValueError("No control operating-range points")
    for m in METHODS:
        active[m]=(active[m]-active.target_us2).abs()
    per=active.groupby(["sku","xyz"],sort=True)[METHODS].mean().reset_index()
    rng=np.random.default_rng(seed)
    sums=np.zeros((draws,len(METHODS)))
    for _,g in per.groupby("xyz",sort=True):
        values=g[METHODS].to_numpy(float)
        idx=rng.integers(0,len(values),size=(draws,len(values)))
        sums+=values[idx].sum(axis=1)
    means=sums/len(per)
    baseline=means[:,METHODS.index("poisson")]
    rows=[]
    for i,m in enumerate(METHODS):
        lo,hi=np.quantile(means[:,i],[.025,.975])
        dlo,dhi=np.quantile(means[:,i]-baseline,[.025,.975])
        rows.append(dict(method=m,curves=len(per),mae_pp=per[m].mean(),
                         mae_ci95_low=lo,mae_ci95_high=hi,
                         delta_vs_poisson_pp=per[m].mean()-per.poisson.mean(),
                         delta_ci95_low=dlo,delta_ci95_high=dhi))
    return pd.DataFrame(rows)


def get_paths():
    from .data_loader import ROOT,load_config
    config=load_config()
    exp=config["experiment"]
    return (ROOT/"reports/private",ROOT/config["paths"]["database"],
        pd.Timestamp(exp.get("forecast_start_date") or exp["calculation_date"]),
        pd.Timestamp(exp["history_end_date"]))


def freeze(missing_extension,missing_control):
    import duckdb
    import catboost
    private,db,start,end=get_paths()
    target=private/BUNDLE_DIR
    if target.exists():
        raise FileExistsError(f"Frozen model bundle already exists: {target}; do not overwrite")
    tasks_path=private/"forecast_control_tasks.xlsx"
    tasks=pd.read_excel(tasks_path,sheet_name="tasks",dtype={"sku":str})
    chosen,replacements=control_selection(tasks,missing_control)
    file_inventory(private/"forecast_reports_control_march",tasks,missing_control)
    frame,meta,dist,membership,imports,_,_=load_development(missing_extension)
    if frame.sku.nunique()!=372 or len(membership)!=372 or set(frame.sku)&set(tasks.sku):
        raise ValueError("Expected 372 disjoint development SKUs")
    with duckdb.connect(str(db),read_only=True) as con:
        original_hashes=con.execute("SELECT source_sha256 FROM forecast_curve_imports").fetchdf().source_sha256.tolist()
    hashes=original_hashes+imports.source_sha256.tolist()
    if len(hashes)!=372 or len(set(hashes))!=372:
        raise ValueError("Invalid development report hashes")
    models,bounds=fit_models(frame,meta,dist)
    with tempfile.TemporaryDirectory(dir=private,prefix="freeze_models_") as tmp:
        tmp=Path(tmp)
        stage=tmp/"bundle"
        stage.mkdir()
        files={}
        for name,model in models.items():
            name_file=f"{name}.cbm"
            model.save_model(str(stage/name_file))
            files[name_file]=sha256(stage/name_file)
        chosen.to_csv(stage/"control_selection.csv",index=False)
        replacements.to_csv(stage/"control_replacements.csv",index=False)
        membership.to_csv(stage/"development_membership.csv",index=False)
        for f in ("control_selection.csv","control_replacements.csv","development_membership.csv"):
            files[f]=sha256(stage/f)
        manifest=dict(protocol_version=1,primary_method=PRIMARY_METHOD,
            selection_metric="macro MAE, US2 70–99%, all-development OOF",
            methods=METHODS,model_names=list(MODEL_NAMES),model_features=MODEL_FEATURES,
            operating_weight=OPERATING_WEIGHT,seed=SEED,catboost_version=catboost.__version__,
            blend_weights=[.5,.5],scale_log_bounds=bounds,
            forecast_start=str(start.date()),history_end=str(end.date()),
            development_skus=sorted(frame.sku.unique().tolist()),
            development_report_sha256=sorted(hashes),missing_extension=sorted(set(missing_extension)),
            missing_control=sorted(set(missing_control)),
            selected_control_ranks=sorted(int(r) for r in chosen.selection_rank),
            control_task_sha256=sha256(tasks_path),database_sha256=sha256(db),files=files)
        (stage/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
        if target.exists():
            raise FileExistsError(target)
        os.rename(stage,target)
    print("=== FROZEN FINAL MODELS ===")
    print("Development SKUs:",frame.sku.nunique(),"Training points:",len(frame))
    print("Primary method:",PRIMARY_METHOD)
    print("Control selected:",len(chosen),"Control labels read: 0")
    print(chosen.groupby("xyz").size().to_string())
    print("Replacements:",len(replacements))
    print(replacements.to_string(index=False))
    print("Model bundle:",target)
    print("Manifest SHA-256:",sha256(target/"manifest.json"))


def amended_selection(tasks, manifest, empty_ranks):
    """Treat operator-confirmed empty reports as unavailable, without changing the model bundle."""
    original, _ = control_selection(tasks, manifest["missing_control"])
    if set(original.selection_rank) != set(manifest["selected_control_ranks"]):
        raise ValueError("Original frozen selection changed")
    empty = set(empty_ranks)
    if not empty or not empty <= set(original.selection_rank):
        raise ValueError("Empty ranks must be selected control reports")
    selected, replacements = control_selection(tasks, set(manifest["missing_control"]) | empty)
    retained = set(original.selection_rank) - empty
    if not retained <= set(selected.selection_rank):
        raise ValueError("Amendment would remove an available original control")
    return selected, replacements


def confirm_empty_report(path):
    """Accept only a structurally absent curve, not a numerically invalid curve."""
    try:
        read_report(path)
    except ValueError as exc:
        if str(exc).startswith("Missing columns:") or str(exc) == "No curve points":
            return str(exc)
        raise
    raise ValueError(f"Report actually contains a valid curve: {path.name}")


def amend_control(empty_ranks):
    private, db, start, end = get_paths()
    target = private / BUNDLE_DIR
    amendment = private / AMENDMENT_FILE
    if (private / RESULT_DIR).exists() or amendment.exists():
        raise FileExistsError("Control result or amendment already exists; do not overwrite")
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task_path = private / "forecast_control_tasks.xlsx"
    if sha256(task_path) != manifest["control_task_sha256"]:
        raise ValueError("Frozen control task list changed")
    tasks = pd.read_excel(task_path, sheet_name="tasks", dtype={"sku":str})
    paths = file_inventory(private / "forecast_reports_control_march", tasks, manifest["missing_control"])
    selected, replacements = amended_selection(tasks, manifest, empty_ranks)
    details = []
    for rank in sorted(set(empty_ranks)):
        reason = confirm_empty_report(paths[rank])
        details.append(dict(rank=rank, filename=paths[rank].name, sha256=sha256(paths[rank]),
                            validation_error=reason, reason="operator_confirmed_empty_FN_report"))
    payload = dict(frozen_manifest_sha256=sha256(manifest_path),
                   empty_reports=details,
                   selected_control_ranks=sorted(int(r) for r in selected.selection_rank))
    # Exclusive creation; the original frozen model files and manifest remain untouched.
    with amendment.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("=== CONTROL AVAILABILITY AMENDMENT ===")
    print("Empty reports:", sorted(set(empty_ranks)))
    print("Control selected:", len(selected))
    print("Replacements:", len(replacements))
    print(replacements.to_string(index=False))
    print(selected.groupby("xyz").size().to_string())
    print("Frozen manifest SHA-256:", sha256(manifest_path))
    print("Amendment:", amendment)
    print("Model bundle unchanged. Replacement labels not read.")


def apply_amendment(path, manifest_path, manifest, tasks, paths):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["frozen_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Amendment refers to a different model bundle")
    empty = [int(item["rank"]) for item in payload["empty_reports"]]
    if len(empty) != len(set(empty)):
        raise ValueError("Duplicate empty rank")
    selected, replacements = amended_selection(tasks, manifest, empty)
    if set(selected.selection_rank) != set(payload["selected_control_ranks"]):
        raise ValueError("Amended control selection changed")
    for item in payload["empty_reports"]:
        source = paths[int(item["rank"])]
        if (item["reason"] != "operator_confirmed_empty_FN_report"
                or source.name != item["filename"] or sha256(source) != item["sha256"]
                or confirm_empty_report(source) != item["validation_error"]):
            raise ValueError("Empty report evidence changed")
    return selected, replacements


def evaluate():
    import duckdb
    from catboost import CatBoostRegressor
    private,db,start,end=get_paths()
    target=private/BUNDLE_DIR
    out=private/RESULT_DIR
    if out.exists():
        raise FileExistsError(f"Control result already exists: {out}; do not rerun or tune on it")
    manifest=json.loads((target/"manifest.json").read_text(encoding="utf-8"))
    if (manifest["primary_method"]!=PRIMARY_METHOD or manifest["methods"]!=METHODS
            or manifest["model_names"]!=list(MODEL_NAMES) or manifest["model_features"]!=MODEL_FEATURES
            or manifest["operating_weight"]!=OPERATING_WEIGHT
            or manifest["forecast_start"]!=str(start.date()) or manifest["history_end"]!=str(end.date())
            or manifest["database_sha256"]!=sha256(db)):
        raise ValueError("Frozen snapshot/protocol changed")
    for file,expected in manifest["files"].items():
        if sha256(target/file)!=expected:
            raise ValueError(f"Frozen file changed: {file}")
    task_path=private/"forecast_control_tasks.xlsx"
    if sha256(task_path)!=manifest["control_task_sha256"]:
        raise ValueError("Frozen control task list changed")
    tasks=pd.read_excel(task_path,sheet_name="tasks",dtype={"sku":str})
    chosen,replacements=control_selection(tasks,manifest["missing_control"])
    ranks=set(chosen.selection_rank)
    if (ranks!=set(manifest["selected_control_ranks"])
            or set(tasks.sku)&set(manifest["development_skus"])):
        raise ValueError("Control selection or separation changed")
    paths=file_inventory(private/"forecast_reports_control_march",tasks,manifest["missing_control"])
    amendment=private/AMENDMENT_FILE
    if amendment.exists():
        chosen,replacements=apply_amendment(amendment,target/"manifest.json",manifest,tasks,paths)
        ranks=set(chosen.selection_rank)
        print("Control availability amendment applied:",amendment.name)
    # Only the selected 100 report labels are read. Other available reserves stay unused.
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for rank in sorted(ranks):
            (tmp/paths[rank].name).symlink_to(paths[rank].resolve())
        points,imports=read_batch(tmp,tasks,end,start,set(tasks.selection_rank)-ranks)
    if (len(imports)!=100 or imports.source_sha256.duplicated().any()
            or set(imports.source_sha256)&set(manifest["development_report_sha256"])):
        raise ValueError("Control report count or source hash overlap")
    with duckdb.connect(str(db),read_only=True) as con:
        features=con.execute("SELECT * FROM sku_curve_features").fetchdf()
        snapshot=tasks.copy()
        for col in ("forecast_start","forecast_end"):
            snapshot[col]=pd.to_datetime(snapshot[col]).dt.strftime("%Y-%m-%d")
        validate_snapshot(snapshot,features,start,end)
        frame=prepare_training_data(canonical_dates(points),canonical_dates(features))
        con.register("_control_keys",frame[["sku","warehouse_id"]].drop_duplicates())
        history=con.execute("""
            SELECT h.sku,h.warehouse_id,h.series_index,h.normalized_sales
            FROM seasonality_adjusted_demand_series h JOIN _control_keys USING (sku,warehouse_id)
        """).fetchdf()
        profiles=con.execute("""
            SELECT p.sku,p.warehouse_id,w.week_number,w.effective_coefficient
            FROM sku_seasonality_profiles p JOIN weekly_seasonality_profiles w USING (profile_id)
            JOIN _control_keys USING (sku,warehouse_id)
        """).fetchdf()
    if set(frame.sku)!=set(chosen.sku):
        raise ValueError("Control label coverage mismatch")
    models={}
    for name in MODEL_NAMES:
        model=CatBoostRegressor()
        model.load_model(str(target/f"{name}.cbm"))
        models[name]=model
    dist=make_distributions(frame,history,profiles)
    pred,diag=predict_models(frame,dist,models,manifest["scale_log_bounds"])
    metrics=score_predictions(pred,METHODS)
    by_xyz=pd.concat([score_predictions(g,METHODS).assign(xyz=xyz)
                      for xyz,g in pred.groupby("xyz")],ignore_index=True)
    ci=bootstrap_mae(pred)
    active=pred.loc[pred.target_us2.between(70,99)].copy()
    for m in METHODS:
        active[m+"_ae"]=(active[m]-active.target_us2).abs()
    error_cols=[m+"_ae" for m in METHODS]
    per=active.groupby(CURVE_KEYS+["xyz"])[error_cols].mean().reset_index()
    unavailable=sorted(set(pred.sku)-set(active.sku))
    print("=== INDEPENDENT CONTROL VALIDATION ===")
    print("Frozen primary method:",PRIMARY_METHOD)
    print("Development SKUs:",len(manifest["development_skus"]),"Control:",pred.sku.nunique())
    print("Control source points:",len(points),"Reconstructed points:",len(frame))
    print("US2 boundary corrections:",int(imports.us2_boundary_corrections.sum()))
    print("Max US2 boundary correction (pp):",imports.max_us2_boundary_correction_pp.max())
    print("Control curves without a point in [70,99]:",len(unavailable))
    print("Controls scored in operating range:",active.sku.nunique(),"Points:",len(active))
    print("\n=== CONTROL METRICS ===")
    print(metrics.round(4).to_string(index=False))
    print("\n=== CONTROL OPERATING RANGE: BY XYZ ===")
    print(by_xyz.loc[by_xyz.subset.eq("operating_70_99")].round(4).to_string(index=False))
    print("\n=== PAIRED SKU BOOTSTRAP INTERVALS (DESCRIPTIVE) ===")
    print(ci.round(4).to_string(index=False))
    print("\n=== MONOTONICITY ===")
    print(diag.round(8).to_string(index=False))
    with tempfile.TemporaryDirectory(dir=private,prefix="final_control_") as tmp:
        stage=Path(tmp)/"results";stage.mkdir()
        for name,value in dict(metrics=metrics,by_xyz=by_xyz,bootstrap_intervals=ci,
            predictions=pred,curve_errors=per,imports=imports,monotonicity=diag,
            control_selection=chosen,control_replacements=replacements).items():
            value.to_csv(stage/f"{name}.csv",index=False)
        (stage/"protocol.json").write_text(json.dumps(dict(manifest_sha256=sha256(target/"manifest.json"),
            primary_method=PRIMARY_METHOD,control_skus=100,operating_skus=active.sku.nunique(),
            control_amendment_sha256=sha256(amendment) if amendment.exists() else None,
            control_without_operating_sku=unavailable),ensure_ascii=False,indent=2),encoding="utf-8")
        if out.exists():
            raise FileExistsError(out)
        os.rename(stage,out)
    print("Saved:",out)
    print("No model fitted on control. Database unchanged.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("freeze")
    p.add_argument("--missing-extension",type=int,nargs="*",required=True)
    p.add_argument("--missing-control",type=int,nargs="*",required=True)
    amend=sub.add_parser("amend-control")
    amend.add_argument("--empty-ranks",type=int,nargs="+",required=True)
    sub.add_parser("evaluate")
    args=parser.parse_args()
    started=time.perf_counter()
    if args.action=="freeze":
        freeze(args.missing_extension,args.missing_control)
    elif args.action=="amend-control":
        amend_control(args.empty_ranks)
    else:
        evaluate()
    print(f"Total elapsed: {time.perf_counter()-started:.2f} s")
