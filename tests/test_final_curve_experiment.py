import unittest
import json
from openpyxl import Workbook
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from src.final_curve_experiment import (control_selection,file_inventory,
    predict_models,fit_models,bootstrap_mae,MODEL_NAMES,PRIMARY_METHOD,METHODS,sha256,
    amended_selection,confirm_empty_report,apply_amendment)
from src.curve_training_data import CURVE_KEYS,HISTORY_FEATURES


def tasks_fixture():
    rows=[]
    for i in range(1,131):
        s="XYZ"[(i-1)%3]
        rows.append(dict(selection_rank=i,sku=f"SKU{i:03}",xyz=s,
           role="primary" if i<=100 else "reserve",
           stratum_order=(i-1)//3+1))
    return pd.DataFrame(rows)


def curve_fixture():
    rows,dist=[],{}
    for i in range(3):
        keys=(f"C{i}",1,pd.Timestamp("2027-03-15"),pd.Timestamp("2027-03-16"))
        base=dict(zip(CURVE_KEYS,keys))
        f=dict.fromkeys(HISTORY_FEATURES,1.)
        f.update(xyz="XYZ"[i],horizon_days=2.,expected_horizon_demand=2.)
        dist[keys]=np.array([0.,2.,4.])
        for q,u in enumerate([0.,100/3,200/3,250/3,99.99]):
            rows.append(dict(base,**f,target_otz=q,target_us2=u,target_coverage_ratio=q/2,
                sample_weight=.2,is_observed_point=True))
    return pd.DataFrame(rows),dist


class FinalExperimentTests(unittest.TestCase):
    def test_control_replacements_follow_stratum_order(self):
        t=tasks_fixture()
        missing=[1,4,2,101,103]
        chosen,r=control_selection(t,missing)
        self.assertEqual(len(chosen),100)
        self.assertEqual(len(r),3)
        self.assertFalse(set(chosen.selection_rank)&set(missing))
        self.assertEqual(r.missing_rank.tolist(),[1,2,4])
        for row in r.itertuples():
            self.assertEqual(t.set_index("selection_rank").loc[row.missing_rank,"xyz"],
                             t.set_index("selection_rank").loc[row.replacement_rank,"xyz"])
        self.assertEqual(r.loc[r.xyz.eq("X"),"replacement_rank"].tolist(),[106,109])
        self.assertEqual(r.loc[r.xyz.eq("Y"),"replacement_rank"].tolist(),[104])
        pd.testing.assert_series_equal(chosen.xyz.value_counts().sort_index(),
            t.loc[t.role.eq("primary"),"xyz"].value_counts().sort_index())

    def test_insufficient_reserve_rejected(self):
        t=tasks_fixture()
        missing=[1]+t.loc[t.role.eq("reserve")&t.xyz.eq("X"),"selection_rank"].tolist()
        with self.assertRaisesRegex(ValueError,"No available reserve"):
            control_selection(t,missing)

    def test_inventory_does_not_open_workbooks(self):
        t=tasks_fixture()
        with TemporaryDirectory() as d:
            root=Path(d)
            for i,sku in zip(t.selection_rank,t.sku):
                if i!=1:
                    (root/f"{i:03}_{sku}_MAR.xlsx").write_bytes(b"not an excel workbook")
            self.assertEqual(len(file_inventory(root,t,[1])),129)
            with self.assertRaisesRegex(ValueError,"declared missing"):
                file_inventory(root,t,[])

    def test_prediction_invariant_to_test_labels(self):
        f,d=curve_fixture()
        models=dict.fromkeys(MODEL_NAMES,object())
        def linear(model,x):
            return np.minimum(x.target_otz.to_numpy()*30,99.99)
        def scale(model,train,val):
            self.assertNotIn("target_us2",val)
            self.assertNotIn("fn_expected_demand",val)
            return np.ones(len(val))
        with patch("src.final_curve_experiment.predict_catboost",side_effect=linear), \
             patch("src.final_curve_experiment.predict_hybrid",side_effect=linear), \
             patch("src.final_curve_experiment.scale_predictions",side_effect=scale):
            a,da=predict_models(f,d,models,[-1.,1.])
            b,db=predict_models(f.assign(target_us2=0.),d,models,[-1.,1.])
        pd.testing.assert_frame_equal(a[METHODS],b[METHODS])
        self.assertTrue(da.raw_reverse_steps.eq(0).all())
        self.assertTrue(a.loc[a.target_otz.eq(0),METHODS].eq(0).all().all())
        ci=bootstrap_mae(a,draws=30)
        self.assertEqual(len(ci),len(METHODS))
        self.assertEqual(ci.loc[ci.method.eq("poisson"),"delta_vs_poisson_pp"].iloc[0],0)

    def test_fit_all_on_development_weighting_only(self):
        f,d=curve_fixture()
        meta=pd.DataFrame({"log_mean_ratio":[-1.,0.,1.]})
        def fit(x):
            self.assertEqual(set(x.sku),set(f.sku))
            return x.sample_weight.copy()
        with patch("src.final_curve_experiment.fit_catboost",side_effect=fit), \
             patch("src.final_curve_experiment.fit_hybrid",side_effect=fit), \
             patch("src.final_curve_experiment.fit_scale",return_value=object()):
            models,bounds=fit_models(f,meta,d)
        self.assertEqual(set(models),set(MODEL_NAMES))
        self.assertEqual(bounds,[-1.,1.])
        self.assertAlmostEqual(models[PRIMARY_METHOD][f.target_us2.between(70,99)].sum(),2.1)

    def test_amendment_preserves_other_controls(self):
        t=tasks_fixture()
        original,_=control_selection(t,[1,4,101,103])
        m=dict(missing_control=[1,4,101,103],selected_control_ranks=original.selection_rank.tolist())
        result,r=amended_selection(t,m,[7])
        self.assertEqual(len(result),100)
        self.assertEqual(len(r),3)
        self.assertEqual(set(original.selection_rank)-{7},set(result.selection_rank)-{112})
        with self.assertRaisesRegex(ValueError,"must be selected"):
            amended_selection(t,m,[130])

    def test_empty_report_only(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"empty.xlsx"
            w=Workbook()
            w.save(p);w.close()
            self.assertTrue(confirm_empty_report(p).startswith("Missing columns:"))
            w=Workbook()
            w.active.append(["Объём, ед.","Вероятность, %","Уровень сервиса II рода, %"])
            w.active.append([0,25,0]);w.active.append([2,75,99.99])
            w.save(p);w.close()
            with self.assertRaisesRegex(ValueError,"valid curve"):
                confirm_empty_report(p)

    def test_apply_amendment_detects_changed_empty_file(self):
        t=tasks_fixture()
        original,_=control_selection(t,[1,4,101,103])
        m=dict(missing_control=[1,4,101,103],selected_control_ranks=original.selection_rank.tolist())
        selected,_=amended_selection(t,m,[7])
        with TemporaryDirectory() as d:
            root=Path(d)
            p=root/"007_SKU007_MAR.xlsx"
            w=Workbook();w.save(p);w.close()
            manifest=root/"manifest.json"
            manifest.write_text(json.dumps(m))
            a=root/"amendment.json"
            a.write_text(json.dumps(dict(frozen_manifest_sha256=sha256(manifest),
                empty_reports=[dict(rank=7,filename=p.name,sha256=sha256(p),
                    validation_error=confirm_empty_report(p),reason="operator_confirmed_empty_FN_report")],
                selected_control_ranks=selected.selection_rank.tolist())))
            actual,_=apply_amendment(a,manifest,m,t,{7:p})
            self.assertEqual(set(actual.selection_rank),set(selected.selection_rank))
            p.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"evidence changed"):
                apply_amendment(a,manifest,m,t,{7:p})

    def test_hash_detects_change(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"file"
            p.write_bytes(b"a")
            old=sha256(p)
            p.write_bytes(b"b")
            self.assertNotEqual(old,sha256(p))
