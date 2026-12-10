import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from src.curve_training_data import CURVE_KEYS,HISTORY_FEATURES
from src.curve_hybrid_experiment import curve_metadata
from src.curve_operating_experiment import operating_weights, compare, predict_fold, METHODS


def fixture():
    rows, moments, dist, members = [],[],{},[]
    for i in range(42):
        keys = (f"SKU{i:02}",1,pd.Timestamp("2027-03-15"),pd.Timestamp("2027-03-16"))
        base=dict(zip(CURVE_KEYS,keys))
        features=dict.fromkeys(HISTORY_FEATURES,1.)
        features.update(xyz="XYZ"[i%3],expected_horizon_demand=2.,horizon_days=2.)
        d=np.array([0.,2.,4.])
        dist[keys]=d
        moments.append(dict(base,fn_expected_demand=2.,fn_demand_std=d.std()))
        batch=0 if i<30 else 1 if i<36 else 2
        members.append(dict(sku=keys[0],batch=batch,
             selection_strategy="original" if batch==0 else "diversity" if i%2 else "population"))
        for q,u in enumerate([0.,100/3,200/3,250/3,99.99]):
            rows.append(dict(base,**features,target_otz=q,target_us2=u,target_coverage_ratio=q/2,
                sample_weight=.2,is_observed_point=True))
    frame=pd.DataFrame(rows)
    return frame,curve_metadata(frame,dist,pd.DataFrame(moments)),dist,pd.DataFrame(members)


class OperatingExperimentTests(unittest.TestCase):
    def test_equal_per_curve_weight_and_70pct_operating(self):
        f,_,_,_=fixture()
        f=f.loc[~((f.sku=="SKU00")&(f.target_otz==1))].copy()
        f["weighted"]=operating_weights(f)
        np.testing.assert_allclose(f.groupby(CURVE_KEYS).weighted.sum(),1.)
        np.testing.assert_allclose(f.loc[f.target_us2.between(70,99)].groupby(CURVE_KEYS).weighted.sum(),.7)
        np.testing.assert_allclose(f.loc[~f.target_us2.between(70,99)].groupby(CURVE_KEYS).weighted.sum(),.3)
        np.testing.assert_allclose(f.sample_weight,.2)

    def test_missing_operating_range_rejected(self):
        f,_,_,_=fixture()
        f=f.loc[~f.target_us2.between(70,99)]
        with self.assertRaises(ValueError):
            operating_weights(f)

    def test_blends_and_train_only_reweighting(self):
        f,m,d,_=fixture()
        tr=f.loc[f.sku.eq("SKU00")].copy()
        va=f.loc[f.sku.eq("SKU01")].copy()
        tm=m.loc[m.sku.eq("SKU00")]
        vm=m.loc[m.sku.eq("SKU01")]
        tr["empirical_bootstrap"]=tr.target_us2
        va["empirical_bootstrap"]=va.target_us2
        va["poisson"]=va.target_us2*.9
        def fit(x):
            self.assertEqual(set(x.sku),{"SKU00"})
            self.assertAlmostEqual(x.loc[x.target_us2.between(70,99),"sample_weight"].sum(),.7)
            return object()
        def pred(model,x):
            self.assertEqual(set(x.sku),{"SKU01"})
            return x.poisson.to_numpy()
        with patch("src.curve_operating_experiment.fit_predict",return_value=(tr,va.copy())), \
             patch("src.curve_operating_experiment.fit_catboost",side_effect=fit), \
             patch("src.curve_operating_experiment.fit_hybrid",side_effect=fit), \
             patch("src.curve_operating_experiment.predict_catboost",side_effect=pred), \
             patch("src.curve_operating_experiment.predict_hybrid",side_effect=pred):
            result=predict_fold(tr,va,tm,vm,d)
        np.testing.assert_allclose(result.poisson_bootstrap_blend,.95*va.target_us2)
        np.testing.assert_allclose(result.hybrid_bootstrap_blend,.95*va.target_us2)
        np.testing.assert_allclose(tr.sample_weight,.2)

    def test_both_validation_scopes_disjoint_complete(self):
        frame,meta,dist,membership=fixture()
        def fake(tr,va,tm,vm,d):
            self.assertFalse(set(tr.sku)&set(va.sku))
            self.assertEqual(set(tr.sku),set(tm.sku))
            self.assertEqual(set(va.sku),set(vm.sku))
            return va.assign(**{method:va.empirical_bootstrap for method in METHODS})
        with patch("src.curve_operating_experiment.predict_fold",side_effect=fake):
            r=compare(frame,meta,dist,membership)
        for scope,count in [("original_fixed",30),("all_development",42)]:
            p=r["oof_predictions"].loc[r["oof_predictions"].scope.eq(scope)]
            self.assertEqual(p.sku.nunique(),count)
            self.assertFalse(p.duplicated(CURVE_KEYS+["target_otz"]).any())
            self.assertTrue(r["metrics"].loc[r["metrics"].scope.eq(scope),"curves"].eq(count).all())
        g=r["assignments"]
        for (scope,fold),a in g.groupby(["scope","fold"]):
            self.assertFalse(set(a.loc[a.role.eq("train"),"sku"])&set(a.loc[a.role.eq("validation"),"sku"]))
            self.assertEqual(a.sku.nunique(),42)
        self.assertEqual(len(r["monotonicity"]),10*len(METHODS))
