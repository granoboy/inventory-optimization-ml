"""Descriptive inverse-curve diagnostics on the completed, frozen control."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .curve_training_data import CURVE_KEYS, SERVICE_CAP
from .curve_operating_experiment import METHODS
from .final_curve_experiment import PRIMARY_METHOD, sha256

# Fixed illustrative targets, not fitted or selected on control outcomes.
TARGETS = (70, 80, 85, 90, 95, 97, 99)


def inverse_diagnostics(frame, methods=METHODS, targets=TARGETS):
    """Minimum integer stock reaching a service target on the saved FN grid."""
    if frame.empty or frame[CURVE_KEYS + ["xyz"]].isna().any().any():
        raise ValueError("Missing curve data")
    if len(set(targets)) != len(targets) or not all(0 < t <= SERVICE_CAP for t in targets):
        raise ValueError("Invalid service targets")
    rows = []
    for key, g in frame.groupby(CURVE_KEYS, sort=True):
        g = g.sort_values("target_otz")
        q = g.target_otz.to_numpy(float)
        if not np.array_equal(q, np.arange(len(g))) or g.xyz.nunique() != 1:
            raise ValueError("Invalid integer grid or XYZ")
        values = g[["target_us2", *methods]].to_numpy(float)
        if (not np.isfinite(values).all() or (values < 0).any()
                or (values > SERVICE_CAP + 1e-8).any()
                or (np.diff(values, axis=0) < -1e-8).any()
                or (np.abs(values[0]) > 1e-8).any()):
            raise ValueError("Invalid service curve")
        reference = values[:, 0]
        for target in targets:
            actual = np.flatnonzero(reference >= target)
            if not len(actual):
                raise ValueError("Reference grid does not reach target")
            ref_q = int(actual[0])
            for i, method in enumerate(methods, 1):
                hit = np.flatnonzero(values[:, i] >= target)
                chosen = int(hit[0]) if len(hit) else None
                attained = float(reference[chosen]) if chosen is not None else np.nan
                delta = chosen - ref_q if chosen is not None else np.nan
                rows.append(dict(zip(CURVE_KEYS, key), xyz=g.xyz.iloc[0],
                    target_us2=target, method=method, reference_otz=ref_q,
                    grid_max_otz=int(q[-1]), predicted_otz=chosen,
                    reached_on_grid=chosen is not None,
                    otz_delta=delta, abs_otz_delta=abs(delta),
                    relative_otz_delta_pct=100 * delta / ref_q if ref_q else np.nan,
                    fn_us2_at_predicted_otz=attained,
                    fn_service_shortfall_pp=max(0., target-attained) if chosen is not None else np.nan,
                    meets_fn_target=bool(attained >= target) if chosen is not None else None))
    return pd.DataFrame(rows)


def summarize(rows, group_cols):
    result = []
    for keys, g in rows.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        hit = g.loc[g.reached_on_grid]
        n = len(g)
        result.append(dict(zip(group_cols, keys), cases=n, reached=len(hit),
            not_reached=n-len(hit), reached_pct=100*len(hit)/n,
            exact_otz_pct=100*hit.otz_delta.eq(0).sum()/len(hit) if len(hit) else np.nan,
            below_reference_pct=100*hit.otz_delta.lt(0).sum()/len(hit) if len(hit) else np.nan,
            above_reference_pct=100*hit.otz_delta.gt(0).sum()/len(hit) if len(hit) else np.nan,
            mean_abs_otz_error=hit.abs_otz_delta.mean(),
            median_relative_otz_delta_pct=hit.relative_otz_delta_pct.median(),
            fn_target_met_pct_among_reached=100*hit.meets_fn_target.eq(True).sum()/len(hit) if len(hit) else np.nan,
            fn_target_met_and_reached_pct_all=100*hit.meets_fn_target.eq(True).sum()/n,
            mean_fn_shortfall_pp=hit.fn_service_shortfall_pp.mean(),
            p95_fn_shortfall_pp=hit.fn_service_shortfall_pp.quantile(.95)))
    return pd.DataFrame(result)


def run():
    from .data_loader import ROOT
    private = ROOT / "reports/private"
    source = private / "final_curve_control"
    manifest = private / "final_curve_models/manifest.json"
    out = private / "curve_decision_diagnostics"
    if out.exists():
        raise FileExistsError(out)
    protocol = json.loads((source / "protocol.json").read_text())
    if protocol["manifest_sha256"] != sha256(manifest) or protocol["primary_method"] != PRIMARY_METHOD:
        raise ValueError("Control protocol does not match frozen model bundle")
    prediction_file = source / "predictions.csv"
    frame = pd.read_csv(prediction_file, dtype={"sku":str})
    chosen = pd.read_csv(source / "control_selection.csv", dtype={"sku":str})
    if (frame.sku.nunique() != 100 or len(chosen) != 100 or set(frame.sku) != set(chosen.sku)
            or len(frame[CURVE_KEYS].drop_duplicates()) != 100):
        raise ValueError("Unexpected control membership")
    rows = inverse_diagnostics(frame)
    totals = summarize(rows, ["method"])
    per_target = summarize(rows, ["method", "target_us2"])
    per_xyz = summarize(rows, ["method", "xyz"])
    if len(rows) != 100*len(METHODS)*len(TARGETS):
        raise ValueError("Incorrect diagnostic coverage")
    print("=== FIXED-TARGET INVERSE-CURVE DIAGNOSTICS ===")
    print("Control SKUs:", frame.sku.nunique(), "Targets:", TARGETS)
    print("Descriptive only; FN-derived grid, no fitting or model selection.")
    print(totals.round(4).to_string(index=False))
    print("\n=== PRIMARY METHOD AND POISSON BY TARGET ===")
    print(per_target.loc[per_target.method.isin([PRIMARY_METHOD,"poisson"])].round(4).to_string(index=False))
    print("\n=== PRIMARY METHOD AND POISSON BY XYZ ===")
    print(per_xyz.loc[per_xyz.method.isin([PRIMARY_METHOD,"poisson"])].round(4).to_string(index=False))
    with tempfile.TemporaryDirectory(dir=private) as temp:
        stage = Path(temp)/"diagnostics"
        stage.mkdir()
        for name, table in dict(decisions=rows, overall=totals, by_target=per_target, by_xyz=per_xyz).items():
            table.to_csv(stage/f"{name}.csv", index=False)
        (stage/"protocol.json").write_text(json.dumps(dict(
            manifest_sha256=sha256(manifest), control_predictions_sha256=sha256(prediction_file),
            control_protocol_sha256=sha256(source/"protocol.json"), targets=list(TARGETS),
            primary_method=PRIMARY_METHOD, descriptive_only=True,
            grid="reference_FN_integer_grid"), indent=2))
        if out.exists():
            raise FileExistsError(out)
        os.rename(stage, out)
    print("Saved:", out)
    print("Frozen models, control results and database unchanged.")


if __name__ == "__main__":
    run()
