import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from pilot.workflow import (choose_threshold, make_features, rank_indices, ranking, make_models,
  load_config, evaluate, reliability, ALLOWED)

class TestPilot(unittest.TestCase):
    def test_threshold_exact(self):
        p=np.array([0.1,.2,.2,.9]); y=np.array([0,1,0,1])
        candidates=np.unique(np.r_[0,p,1])
        expected=max(candidates,key=lambda t:(f1_score(y,p>=t,zero_division=0),t))
        self.assertEqual(choose_threshold(y,p),expected)
    def test_ranking(self):
        y=np.array([1,0,1,0]); p=np.array([.9,.8,.7,.6])
        r=ranking(y,p,range(4),42,[.25,.5])[0]
        self.assertEqual((r['k'],r['positives'],r['precision'],r['gains'],r['lift']),(1,1,1.,.5,2.))
    def test_tie_deterministic(self):
        p=np.ones(50)
        a=rank_indices(p,range(50),42)
        np.testing.assert_array_equal(a,rank_indices(p,range(50),42))
        self.assertFalse(np.array_equal(a,np.arange(50)))
    def test_no_leakage_and_sentinel(self):
        d=pd.DataFrame({'housing':['yes','no'],'loan':['no','yes'],'pdays':[999,2],
            'previous':[0,2],'poutcome':['nonexistent','success'],'duration':[4,99],'y':['no','yes']})
        x=make_features(d)
        self.assertNotIn('duration',x)
        self.assertNotIn('y',x)
        self.assertEqual(x.pdays_observed.tolist(),[0,2])
        self.assertEqual(x.pdays_no_previous.tolist(),[1,0])
    def test_unseen_category(self):
        d=pd.DataFrame({'housing':['yes','no','yes','no'],'loan':['no','yes','no','yes'],
           'pdays':[999,2,3,999],'previous':[0,2,1,0],'poutcome':['nonexistent','success','failure','nonexistent']})
        x=make_features(d); y=[0,1,1,0]
        unseen=d.iloc[:1].copy(); unseen['housing']='unseen'; unseen['pdays']=np.nan
        for model in make_models(load_config()).values():
            model.fit(x,y); self.assertTrue(np.isfinite(model.predict_proba(make_features(unseen))).all())
    def test_reliability_bounds(self):
        rows=reliability(np.array([0,1]),np.array([0.,1.]),10)
        self.assertEqual(sum(r['count'] for r in rows),2)
        self.assertEqual(rows[-1]['observed_rate'],1)
if __name__=='__main__': unittest.main()
