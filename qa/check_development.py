"""Independent T06 checks. Never parse reserved holdout records; run from repo root."""
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score, brier_score_loss
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pilot import workflow as w

def main():
    c=w.load_config()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    assert c['dataset_sha256']==manifest['csv_sha256']==w.digest(ROOT/manifest['local_path'])
    d=w.load_data(c)
    assert len(d)==c['validation_stop'] and list(d.columns)==w.ALLOWED+['y']
    assert set(d.columns)-{'y'}==set(c['features'])
    # Known-case ranking: top half contains both positives; lift 2, gains 1.
    y=np.array([1,0,1,0]); p=np.array([.9,.1,.8,.2]); idx=np.arange(100,104)
    r=w.ranking(y,p,idx,c['seed'],[.5])[0]
    assert r['k']==2 and r['positives']==2 and r['precision']==1 and r['gains']==1 and r['lift']==2
    assert r['expected_random_positives']==1
    assert w.choose_threshold(y,p)==.8
    # Explicit brute force threshold oracle, including ties and extremes.
    rng=np.random.default_rng(104)
    for _ in range(128):
        y=rng.integers(0,2,20); p=rng.choice(np.linspace(0,1,11),20)
        expected=max(np.unique(np.r_[0.,p,1.]),key=lambda t:(f1_score(y,p>=t,zero_division=0),t))
        assert w.choose_threshold(y,p)==expected
    tied=np.ones(8)*.5; indices=np.arange(100,108)
    expect=sorted(range(8),key=lambda j:(hashlib.sha256(f"{c['seed']}:{indices[j]}".encode()).hexdigest(),indices[j]))
    assert w.rank_indices(tied,indices,c['seed']).tolist()==expect
    # Sentinel and missing transform, including unseen categories at predict time.
    example=pd.DataFrame({'housing':['yes','unknown','new-category',np.nan],'loan':['no']*4,
        'pdays':[999,7,10,np.nan],'previous':[0,1,2,np.nan],'poutcome':['nonexistent','success','new-category',np.nan]})
    features=w.make_features(example)
    assert features.pdays_no_previous.tolist()[:3]==[1.,0.,0.]
    assert features.pdays_observed.tolist()[:3]==[0.,7.,10.]
    assert features.pdays_observed.isna().iloc[3]
    # Repeat development in memory; compare frozen validation, not final test.
    models,res=w.train_development(c,d)
    frozen=w.read_json(ROOT/'experiments/validation_metrics.json')
    for key in ['winner','thresholds','models']:
        assert frozen[key]==res[key],key
    assert res['test_rows_parsed']==0
    t=d.iloc[:c['train_stop']]; v=d.iloc[c['train_stop']:]; X=w.make_features(t)
    # Direct inspection of fitted means = training only, not validation.
    for name,m in models.items():
        fitted=m.named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale'].mean_
        assert np.allclose(fitted,X[w.NUM].fillna(X[w.NUM].median()).mean().to_numpy())
        out=m.predict_proba(features)[:,1]
        assert np.isfinite(out).all() and ((out>=0)&(out<=1)).all()
        p=m.predict_proba(w.make_features(v))[:,1]; y=w.target(v); mr=res['models'][name]
        assert math.isclose(mr['average_precision'],average_precision_score(y,p))
        assert math.isclose(mr['roc_auc'],roc_auc_score(y,p))
        assert math.isclose(mr['brier_score'],brier_score_loss(y,p))
        assert math.isclose(mr['f1'],f1_score(y,p>=res['thresholds'][name],zero_division=0))
        assert sum(sum(row) for row in mr['confusion_matrix'])==len(v)
    print('PASS: hash, feature whitelist, development-only, threshold oracle x128, known-case lift/gains, tied ranking, missing/sentinel/unseen categories, train-only fit statistics, deterministic replay, independent metric checks.')
if __name__=='__main__': main()
