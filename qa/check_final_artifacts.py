"""Post-run arithmetic check only, no reads of original holdout, no retraining."""
from pathlib import Path
import json, hashlib, math
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/RUN-001'

def read(p): return json.loads(p.read_text())
def eq(a,b): assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),(a,b)

def main():
    cfg=read(ROOT/'experiments/config.json'); val=read(ROOT/'experiments/validation_metrics.json'); final=read(RUN/'metrics.json'); pred=pd.read_csv(RUN/'predictions.csv')
    assert final['winner_from_validation']==val['winner']
    assert final['provenance']==val['provenance']
    assert list(pred.columns)==['rank','score','observed_target']
    n=cfg['test_stop']-cfg['validation_stop']; assert len(pred)==n
    assert np.array_equal(pred['rank'],np.arange(1,n+1)); assert pred.score.is_monotonic_decreasing and pred.score.between(0,100).all()
    assert set(pred.observed_target)=={0,1}; y=pred.observed_target.to_numpy(); p=pred.score.to_numpy()/100
    model=final['models'][val['winner']]
    eq(model['average_precision'],average_precision_score(y,p)); eq(model['roc_auc'],roc_auc_score(y,p)); eq(model['brier_score'],brier_score_loss(y,p))
    # CSV round-trip can differ at ulp; use original threshold with tolerance for ties.
    binary=(p>=model['threshold'])|np.isclose(p,model['threshold'],atol=1e-15,rtol=0)
    eq(model['f1'],f1_score(y,binary,zero_division=0)); eq(model['precision'],precision_score(y,binary,zero_division=0)); eq(model['recall'],recall_score(y,binary,zero_division=0)); assert model['confusion_matrix']==confusion_matrix(y,binary,labels=[0,1]).tolist()
    for name,metric in final['models'].items():
        assert metric['rows']==n and metric['positives']==int(y.sum()); eq(metric['prevalence'],float(y.mean())); assert metric['threshold']==val['thresholds'][name]
        cm=np.asarray(metric['confusion_matrix']); assert cm.sum()==n; assert cm[1,:].sum()==int(y.sum()); eq(metric['accuracy'],float(cm.trace()/n))
        assert sum(b['count'] for b in metric['reliability'])==n
        eq(sum(b['count']*b['observed_rate'] for b in metric['reliability'])/n,float(y.mean()))
        for r in metric['ranking']:
            assert r['k']==math.ceil(r['fraction']*n); eq(r['precision'],r['positives']/r['k']); eq(r['gains'],r['positives']/int(y.sum())); eq(r['lift'],r['precision']/float(y.mean())); eq(r['expected_random_positives'],r['k']*float(y.mean())); eq(r['recall'],r['gains'])
            if name==val['winner']: assert r['positives']==int(y[:r['k']].sum())
    print('PASS: final artifacts provenance/winner/threshold frozen; sanitized ordered ranks; independent AP/ROC/Brier/F1/precision/recall/confusion/lift/gains; all-model consistency, calibration bin counts. No original holdout read.')

if __name__=='__main__': main()
