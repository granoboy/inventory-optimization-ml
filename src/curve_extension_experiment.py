"""Paired development CV with two nested extensions and unchanged validation SKUs."""
import argparse
import time

import pandas as pd

from .development_extension import validate_snapshot
from .forecast_curve_loader import read_batch
from .curve_training_data import CURVE_KEYS, prepare_training_data
from .curve_model_experiment import poisson_service, score_predictions
from .curve_hybrid_experiment import make_distributions, curve_metadata, cv_partitions, predict_distribution
from .curve_learning_curve import MODELS, BASELINES, fit_predict, enforce_curve_invariants, operating_scores

DATE_COLUMNS = ["history_end_date", "forecast_start", "forecast_end"]


def canonical_dates(frame):
    result = frame.copy()
    for col in DATE_COLUMNS:
        if col in result:
            result[col] = pd.to_datetime(result[col])
    return result


def validate_tasks(original, control, extension, features, start, end):
    """Only frozen task metadata is consulted for control exclusion."""
    for tasks, n, label in [(control, 130, "control"), (extension, 200, "extension")]:
        if (len(tasks) != n or tasks.sku.isna().any() or tasks.sku.nunique() != n
                or set(tasks.selection_rank) != set(range(1, n+1))):
            raise ValueError(f"Invalid frozen {label} tasks")
        normalized = tasks.copy()
        for col in ("forecast_start", "forecast_end"):
            normalized[col] = pd.to_datetime(normalized[col]).dt.strftime("%Y-%m-%d")
        validate_snapshot(normalized, features, start, end)
    if (len(original) != 200 or original.sku.nunique() != 200
            or set(original.sku) & set(control.sku)
            or set(extension.sku) & (set(original.sku) | set(control.sku))):
        raise ValueError("Invalid original tasks or overlapping development/control pools")
    if (not extension.batch.eq((extension.selection_rank-1)//100+1).all()
            or extension.groupby(["batch", "selection_strategy"]).size().to_dict()
            != {(b, s): 50 for b in (1, 2) for s in ("diversity", "population")}):
        raise ValueError("Invalid frozen extension batches")
    if (not control.loc[control.selection_rank <= 100, "role"].eq("primary").all()
            or not control.loc[control.selection_rank > 100, "role"].eq("reserve").all()):
        raise ValueError("Invalid frozen control roles")


def paired_experiment(frame, meta, distributions, membership):
    """Original validation sets only; additional SKUs enter training only."""
    if (not frame.index.is_unique or meta.sku.duplicated().any()
            or membership.sku.duplicated().any()
            or set(frame.sku) != set(meta.sku) or set(frame.sku) != set(membership.sku)
            or set(membership.batch) != {0, 1, 2}):
        raise ValueError("Invalid development membership")
    ids = {int(b): set(g.sku) for b, g in membership.groupby("batch")}
    frame = frame.copy()
    frame["poisson"] = poisson_service(frame.expected_horizon_demand, frame.target_otz)
    frame["empirical_bootstrap"] = predict_distribution(frame, distributions)
    original = frame.loc[frame.sku.isin(ids[0])].copy()
    folds = list(cv_partitions(meta.loc[meta.sku.isin(ids[0])]))
    baseline = operating_scores(original, BASELINES)
    summaries, fold_metrics, predictions, assignments, strata, errors = [], [], [], [], [], []
    for batch in (0, 1, 2):
        extra = set().union(*(ids[b] for b in range(1, batch+1)))
        chunks, training_scores, sizes = [], [], []
        for fold, (old_train, val) in enumerate(folds, 1):
            train = old_train | extra
            if train & val:
                raise ValueError("Validation SKU leakage")
            tr = frame.loc[frame.sku.isin(train)].copy()
            va = frame.loc[frame.sku.isin(val)].copy()
            tm = meta.loc[meta.sku.isin(train)].copy()
            vm = meta.loc[meta.sku.isin(val)].copy()
            tr_pred, va_pred = fit_predict(tr, va, tm, vm, distributions)
            diag = []
            for part, data in [("train", tr_pred), ("validation", va_pred)]:
                d = pd.DataFrame([enforce_curve_invariants(data, m) for m in MODELS])
                diag.append(d.rename(columns={c:f"{part}_{c}" for c in d if c != "method"}))
            # Compare training error on the SAME original training SKUs across scenarios.
            train_ref = operating_scores(tr_pred.loc[tr_pred.sku.isin(old_train)], MODELS)
            train_all = score_predictions(tr_pred, MODELS)
            train_all = train_all.loc[train_all.subset.eq("operating_70_99")]
            val_score = operating_scores(va_pred, MODELS)
            metrics = val_score.merge(train_ref[["method", "mae_pp"]].rename(
                columns={"mae_pp":"original_train_mae_pp"}), on="method", validate="one_to_one")
            metrics = metrics.merge(train_all[["method","mae_pp","curves"]].rename(
                columns={"mae_pp":"all_train_mae_pp","curves":"train_operating_curves"}),
                on="method", validate="one_to_one")
            for d in diag:
                metrics = metrics.merge(d, on="method", validate="one_to_one")
            fold_metrics.append(metrics.assign(batch=batch, fold=fold, train_skus=len(train)))
            training_scores.append(metrics[["method","original_train_mae_pp","all_train_mae_pp"]])
            va_pred["fold"] = fold
            chunks.append(va_pred)
            sizes.append(len(train))
            assignments.extend(dict(batch=batch, fold=fold, sku=s, role=role)
                for role, group in [("train", train), ("validation", val)] for s in sorted(group))
        oof = pd.concat(chunks).sort_index()
        if not oof.index.equals(original.sort_index().index):
            raise ValueError("Validation must cover precisely the original curves")
        score = operating_scores(oof, MODELS)
        train_mean = pd.concat(training_scores).groupby("method").mean()
        score = score.merge(train_mean.reset_index(), on="method", validate="one_to_one")
        score["gap_pp"] = score.mae_pp - score.original_train_mae_pp
        summaries.append(score.assign(batch=batch, development_skus=len(ids[0])+len(extra),
                    train_min=min(sizes), train_max=max(sizes)))
        active = oof.loc[oof.target_us2.between(70, 99)].copy()
        for method in MODELS:
            active[method+"_ae"] = (active[method]-active.target_us2).abs()
        per = active.groupby(["sku", "xyz"])[[m+"_ae" for m in MODELS]].mean().reset_index()
        errors.append(per.assign(batch=batch))
        for xyz, group in oof.groupby("xyz"):
            strata.append(operating_scores(group, MODELS).assign(batch=batch, xyz=xyz))
        predictions.append(oof.assign(batch=batch))
        print(f"Extension stage {batch}: development={len(ids[0])+len(extra)}, "
              f"train={min(sizes)}-{max(sizes)}, validation={len(ids[0])} across 5 folds", flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    ref = summary.loc[summary.batch.eq(0)].set_index("method").mae_pp
    summary["delta_vs_original_pp"] = summary.mae_pp - summary.method.map(ref)
    per_sku = pd.concat(errors, ignore_index=True)
    pairs = []
    for b in (1, 2):
        a = per_sku.loc[per_sku.batch.eq(0)].set_index("sku")
        c = per_sku.loc[per_sku.batch.eq(b)].set_index("sku").reindex(a.index)
        for m in MODELS:
            delta = c[m+"_ae"] - a[m+"_ae"]
            pairs.append(dict(batch=b, method=m, curves=len(delta),
                improved=int((delta < -1e-8).sum()), worsened=int((delta > 1e-8).sum()),
                unchanged=int(delta.abs().le(1e-8).sum()), median_delta_pp=delta.median(),
                mean_delta_pp=delta.mean()))
    return dict(baselines=baseline, summary=summary, fold_metrics=pd.concat(fold_metrics, ignore_index=True),
        oof_predictions=pd.concat(predictions, ignore_index=True), assignments=pd.DataFrame(assignments),
        by_xyz=pd.concat(strata, ignore_index=True), per_sku_errors=per_sku, paired_changes=pd.DataFrame(pairs))


def load_development(missing_ranks, check_only=False):
    """Read and validate frozen development data; no control report contents."""
    import duckdb
    from .data_loader import ROOT, load_config
    config = load_config()
    exp = config["experiment"]
    start = pd.Timestamp(exp.get("forecast_start_date") or exp["calculation_date"])
    end = pd.Timestamp(exp["history_end_date"])
    private = ROOT / "reports/private"
    tasks = pd.read_excel(private / "forecast_extension_tasks.xlsx", sheet_name="tasks", dtype={"sku":str})
    control = pd.read_excel(private / "forecast_control_tasks.xlsx", sheet_name="tasks", dtype={"sku":str})
    with duckdb.connect(str(ROOT/config["paths"]["database"]), read_only=True) as con:
        original = con.execute("SELECT sku FROM sku_selection_ranked WHERE selection_rank <= 200").fetchdf()
        features = con.execute("SELECT * FROM sku_curve_features").fetchdf()
        validate_tasks(original, control, tasks, features, start, end)
        initial = canonical_dates(con.execute("SELECT * FROM curve_training_data ORDER BY selection_rank, target_otz").fetchdf())
        fn0 = canonical_dates(con.execute("SELECT * FROM forecast_curve_imports ORDER BY selection_rank").fetchdf())
        if (initial.sku.nunique() != 183 or fn0.sku.nunique() != 183 or len(fn0) != 183
                or set(initial.sku) != set(fn0.sku) or not set(initial.sku) <= set(original.sku)
                or not initial.history_end_date.eq(end).all() or not initial.forecast_start.eq(start).all()):
            raise ValueError("Original 183-curve snapshot mismatch")
        points, imports = read_batch(private/"forecast_reports_extension_march", tasks, end, start, missing_ranks)
        points, imports = canonical_dates(points), canonical_dates(imports)
        new = prepare_training_data(points, canonical_dates(features))
        membership = tasks[["sku","batch","selection_strategy","selection_rank"]].merge(
            imports[["sku"]], on="sku", validate="one_to_one")
        membership = pd.concat([initial[["sku","selection_rank"]].drop_duplicates().assign(
            batch=0,selection_strategy="original"), membership], ignore_index=True)
        if (membership.sku.duplicated().any() or set(membership.sku) & set(control.sku)
                or set(new.sku) != set(imports.sku)):
            raise ValueError("Development/control overlap or missing extension curves")
        counts = membership.groupby(["batch","selection_strategy"]).size().rename("sku_count").reset_index()
        frame = pd.concat([initial,new], ignore_index=True)
        fn = pd.concat([fn0,imports], ignore_index=True)
        if fn.source_sha256.duplicated().any():
            raise ValueError("Identical report hashes across development tasks; verify source files")
        distribution_counts = frame.groupby("sku").target_us2.apply(lambda x: x.between(70,99).sum())
        print("=== EXTENSION VALIDATION ===")
        print("Original curves:", initial.sku.nunique(), "Extension curves:",new.sku.nunique())
        print("Extension source points:",len(points),"Extension reconstructed training points:",len(new))
        print("US2 boundary corrections:", int(imports.us2_boundary_corrections.sum()))
        print("Max US2 boundary correction (pp):", imports.max_us2_boundary_correction_pp.max())
        corrected = imports.loc[imports.us2_boundary_corrections.gt(0),
            ["selection_rank","us2_boundary_corrections","max_us2_boundary_correction_pp"]]
        if not corrected.empty:
            print(corrected.to_string(index=False))
        print("Missing extension ranks:",sorted(missing_ranks))
        print(counts.to_string(index=False))
        print("Development curves without a point in [70,99]:",int(distribution_counts.eq(0).sum()))
        print("Total development SKUs:",frame.sku.nunique(),"Independent control used: 0")
        if check_only:
            print("Validation only; database unchanged.")
            return
        con.register("_extension_keys", frame[["sku","warehouse_id"]].drop_duplicates())
        history = con.execute("""
            SELECT h.sku,h.warehouse_id,h.series_index,h.normalized_sales
            FROM seasonality_adjusted_demand_series h JOIN _extension_keys USING (sku,warehouse_id)
        """).fetchdf()
        profiles = con.execute("""
            SELECT p.sku,p.warehouse_id,w.week_number,w.effective_coefficient
            FROM sku_seasonality_profiles p JOIN weekly_seasonality_profiles w USING (profile_id)
            JOIN _extension_keys USING (sku,warehouse_id)
        """).fetchdf()
    distributions = make_distributions(frame, history, profiles)
    meta = curve_metadata(frame, distributions, fn)
    return frame, meta, distributions, membership, imports, new, private


def run(missing_ranks, check_only=False):
    started = time.perf_counter()
    data = load_development(missing_ranks, check_only)
    if check_only:
        return
    frame, meta, distributions, membership, imports, new, private = data
    results = paired_experiment(frame, meta, distributions, membership)
    print("\n=== FIXED BASELINES (ORIGINAL 183 VALIDATION SKUs, 70-99%) ===")
    print(results["baselines"].round(4).to_string(index=False))
    print("\n=== PAIRED LEARNING EXPERIMENT ===")
    columns = ["batch","development_skus","method","train_min","train_max","curves","mae_pp",
               "rmse_pp","within_1pp_pct","within_2pp_pct","worst_curve_mae_pp",
               "original_train_mae_pp","gap_pp","delta_vs_original_pp"]
    print(results["summary"][columns].round(4).to_string(index=False))
    print("\n=== PAIRED SKU CHANGES VS ORIGINAL ===")
    print(results["paired_changes"].round(4).to_string(index=False))
    out = private/"curve_extension_experiment"
    out.mkdir(parents=True, exist_ok=True)
    for name,data in {**results,"membership":membership,"extension_imports":imports,
                      "extension_training_data":new}.items():
        data.to_csv(out/f"{name}.csv",index=False)
    print("\nSaved to reports/private/curve_extension_experiment/")
    print("Database unchanged. Control report contents not read.")
    print(f"Total elapsed: {time.perf_counter()-started:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missing-ranks", type=int, nargs="*", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.missing_ranks,args.check_only)
