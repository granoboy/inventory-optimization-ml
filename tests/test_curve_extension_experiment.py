import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from src.curve_training_data import CURVE_KEYS, HISTORY_FEATURES
from src.curve_hybrid_experiment import curve_metadata, cv_partitions
from src.curve_extension_experiment import paired_experiment, canonical_dates, validate_tasks
from src.control_sample import TASK_COLUMNS


def fixture():
    rows, moments, distributions, membership = [], [], {}, []
    for i in range(42):
        keys = (f"SKU{i:02}", 1, pd.Timestamp("2027-03-15"), pd.Timestamp("2027-03-16"))
        context = dict(zip(CURVE_KEYS, keys))
        h = dict.fromkeys(HISTORY_FEATURES, 1.)
        h.update(xyz="XYZ"[i%3], expected_horizon_demand=2., horizon_days=2.)
        d = np.array([0.,2.,4.])
        distributions[keys] = d
        moments.append(dict(context,fn_expected_demand=2.,fn_demand_std=d.std()))
        membership.append(dict(sku=keys[0], batch=0 if i<30 else 1 if i<36 else 2))
        u = [0.,100/3,200/3,250/3,99.99]
        # An extension SKU can have no stock level in the operating interval.
        if i==41:
            u = [0.,50.,99.99,99.99,99.99]
        for q, value in enumerate(u):
            rows.append(dict(context,**h,target_otz=q,target_us2=value,
                target_coverage_ratio=q/2,sample_weight=.2,is_observed_point=True))
    frame = pd.DataFrame(rows)
    return frame,curve_metadata(frame,distributions,pd.DataFrame(moments)),distributions,pd.DataFrame(membership)


class TestExtensionExperiment(unittest.TestCase):
    def test_paired_folds_and_nested_training(self):
        frame,meta,dist,membership = fixture()
        initial = set(membership.loc[membership.batch.eq(0),"sku"])
        calls = []
        def fit(tr,va,tm,vm,d):
            ids, valid = set(tr.sku),set(va.sku)
            self.assertFalse(ids & valid)
            self.assertTrue(valid <= initial)
            self.assertEqual(ids,set(tm.sku))
            self.assertEqual(valid,set(vm.sku))
            calls.append((ids,valid))
            return tuple(x.assign(catboost=x.empirical_bootstrap,ml_scale=x.empirical_bootstrap,
                                  hybrid_catboost=x.empirical_bootstrap) for x in (tr,va))
        with patch("src.curve_extension_experiment.fit_predict",side_effect=fit):
            r = paired_experiment(frame,meta,dist,membership)
        self.assertEqual(len(calls),15)
        for i in range(5):
            self.assertEqual(calls[i][1],calls[i+5][1])
            self.assertEqual(calls[i][1],calls[i+10][1])
            self.assertTrue(calls[i][0] < calls[i+5][0] < calls[i+10][0])
        self.assertEqual(r["summary"].train_min.tolist(),[24]*3+[30]*3+[36]*3)
        self.assertTrue(r["summary"].curves.eq(30).all())
        self.assertTrue(r["summary"].delta_vs_original_pp.abs().lt(1e-8).all())
        self.assertEqual(len(r["oof_predictions"]),30*5*3)
        self.assertTrue(r["paired_changes"].unchanged.eq(30).all())
        self.assertTrue(r["fold_metrics"].loc[r["fold_metrics"].batch.eq(2),"train_operating_curves"].eq(35).all())
        self.assertEqual(set(r["oof_predictions"].sku),initial)

    def test_membership_overlap_rejected(self):
        f,m,d,a=fixture()
        with self.assertRaises(ValueError):
            paired_experiment(f,m,d,pd.concat([a,a.iloc[:1]],ignore_index=True))

    def test_date_normalization(self):
        df=pd.DataFrame({"forecast_start":[pd.Timestamp("2027-03-15").date()]})
        self.assertEqual(canonical_dates(df).forecast_start.iloc[0],pd.Timestamp("2027-03-15"))

    def test_frozen_tasks_fail_on_overlap(self):
        original=pd.DataFrame({"sku":[f"O{i}" for i in range(200)]})
        start,end=pd.Timestamp("2027-03-15"),pd.Timestamp("2026-12-04")
        def tasks(prefix,n):
            return pd.DataFrame([dict(sku=f"{prefix}{i}",warehouse_id=1,xyz="X",
                analysis_days=30,horizon_days=7,order_period_days=7,extra_stock_days=0,
                forecast_start=start,forecast_end=start+pd.Timedelta(days=6),
                selection_rank=i) for i in range(1,n+1)])
        c=tasks("C",130)
        c["role"]=np.where(c.selection_rank<=100,"primary","reserve")
        e=tasks("E",200)
        e["batch"]=(e.selection_rank-1)//100+1
        e["selection_strategy"]=np.where(e.selection_rank%2,"diversity","population")
        f=pd.concat([c,e])[TASK_COLUMNS]
        validate_tasks(original,c,e,f,start,end)
        original.loc[0,"sku"]=c.sku.iloc[0]
        with self.assertRaisesRegex(ValueError,"overlapping"):
            validate_tasks(original,c,e,f,start,end)
