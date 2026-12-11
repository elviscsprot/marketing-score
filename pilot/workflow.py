"""Marketing Score: reproducible development and explicitly gated test evaluation."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import time
import platform
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
 recall_score, f1_score, confusion_matrix, brier_score_loss, precision_recall_curve,
 roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CAT = ['housing','loan','poutcome']
NUM = ['pdays_no_previous','pdays_observed','previous']
ALLOWED = ['housing','loan','pdays','previous','poutcome']

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def load_config():
    c = read_json(ROOT/'experiments/config.json')
    assert c['features'] == ALLOWED
    assert 0 < c['train_stop'] < c['validation_stop'] < c['test_stop'] == c['rows']
    for key,a,b in [('train',0,c['train_stop']),('validation',c['train_stop'],c['validation_stop']),('test',c['validation_stop'],c['test_stop'])]:
        assert hashlib.sha256(''.join(f'{i}\n' for i in range(a,b)).encode('ascii')).hexdigest()==c['split_index_hashes'][key]
    return c

def load_data(c, *, final=False):
    m = read_json(ROOT/'data/manifest.json')
    path = ROOT/m['local_path']
    if c['dataset_sha256'] != m['csv_sha256'] or digest(path) != m['csv_sha256']:
        raise ValueError('Dataset SHA256 diverge do manifesto')
    if c['validation_stop'] >= m['rows']:
        raise ValueError('Holdout não reservado')
    # Development never parses the reserved rows.
    n = m['rows'] if final else c['validation_stop']
    d = pd.read_csv(path, sep=m['delimiter'], nrows=n, usecols=ALLOWED+['y'])
    if len(d) != n or not d.y.isin(['yes','no']).all():
        raise ValueError('Dataset inválido')
    return d

def make_features(d):
    """Deterministic row-wise transform; no fitted statistics."""
    out = d[ALLOWED].copy()
    p = pd.to_numeric(out.pop('pdays'), errors='raise')
    out['pdays_no_previous'] = p.eq(999).astype(float).where(p.notna())
    out['pdays_observed'] = p.mask(p.eq(999), 0)
    return out[CAT+NUM]

def target(d):
    return d.y.map({'no':0,'yes':1}).to_numpy()

def make_models(c):
    def prep():
        return ColumnTransformer([
          ('categorical', Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='__missing__')),
            ('encode', OneHotEncoder(handle_unknown='ignore'))]), CAT),
          ('numeric', Pipeline([('impute',SimpleImputer(strategy='median')),
            ('scale',StandardScaler())]),NUM)], remainder='drop')
    models = {'baseline':DummyClassifier(**c['models']['baseline']),
       'logistic':LogisticRegression(random_state=c['seed'],**c['models']['logistic']),
       'random_forest':RandomForestClassifier(random_state=c['seed'],**c['models']['random_forest'])}
    return {name:Pipeline([('preprocess',prep()),('model',model)]) for name,model in models.items()}

def choose_threshold(y,p):
    # Candidate scores plus boundaries; vectorized exact search.
    thresholds=np.unique(np.r_[0.,p,1.])
    order=np.argsort(-p,kind='stable'); scores=p[order]; ys=y[order]
    count=np.searchsorted(-scores,-thresholds,side='right')
    tp=np.r_[0,np.cumsum(ys)][count]
    den=count+int(y.sum())
    f=np.divide(2*tp,den,out=np.zeros(len(den),dtype=float),where=den!=0)
    return float(thresholds[np.flatnonzero(f==f.max())[-1]])

def rank_indices(p, indices, seed):
    tie=np.array([hashlib.sha256(f'{seed}:{i}'.encode()).hexdigest() for i in indices])
    return np.lexsort((np.asarray(indices),tie,-np.asarray(p)))

def ranking(y,p,indices,seed,fractions):
    order=rank_indices(p,indices,seed)
    prev=float(y.mean())
    rows=[]
    for f in fractions:
        k=math.ceil(f*len(y)); hits=int(y[order[:k]].sum())
        rows.append({'fraction':f,'k':k,'positives':hits,'precision':hits/k,
         'gains':hits/int(y.sum()) if y.sum() else None,
         'recall':hits/int(y.sum()) if y.sum() else None,
         'lift':(hits/k)/prev if prev else None,'expected_random_positives':k*prev})
    return rows

def reliability(y,p,bins):
    edges=np.linspace(0.,1.,bins+1)
    idx=np.searchsorted(edges[1:-1],p,side='right')
    return [{'lower':float(edges[i]),'upper':float(edges[i+1]),'count':int((idx==i).sum()),
        'mean_score':float(p[idx==i].mean()),'observed_rate':float(y[idx==i].mean())}
        for i in range(bins) if (idx==i).any()]

def evaluate(y,p,indices,threshold,c):
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Scores inválidos')
    pred=(p>=threshold).astype(int)
    return {'rows':len(y),'positives':int(y.sum()),'prevalence':float(y.mean()),
      'average_precision':float(average_precision_score(y,p)),
      'roc_auc':float(roc_auc_score(y,p)), 'brier_score':float(brier_score_loss(y,p)),
      'accuracy':float((pred==y).mean()),
      'reliability':reliability(y,p,c['evaluation']['reliability_bins']),
      'threshold':threshold,'precision':float(precision_score(y,pred,zero_division=0)),
      'recall':float(recall_score(y,pred,zero_division=0)),
      'f1':float(f1_score(y,pred,zero_division=0)),
      'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(),
      'ranking':ranking(y,p,indices,c['seed'],c['rank']['fractions'])}

def train_development(c,d):
    train=d.iloc[:c['train_stop']]; val=d.iloc[c['train_stop']:c['validation_stop']]
    X=make_features(train); Xv=make_features(val); y=target(train); yv=target(val)
    models=make_models(c); metrics={}; thresholds={}
    for name,model in models.items():
        model.fit(X,y)
        p=model.predict_proba(Xv)[:,1]
        t=choose_threshold(yv,p)
        thresholds[name]=t
        metrics[name]=evaluate(yv,p,val.index,t,c)
    # tie order frozen in config; max stable for equal AP
    winner=max(c['selection']['tie_order'], key=lambda name:metrics[name]['average_precision'])
    return models, {'scope':'validation_only','winner':winner,'thresholds':thresholds,'models':metrics,
       'train_rows':len(train),'validation_rows':len(val),'test_rows_parsed':0}

def provenance(c):
    m=read_json(ROOT/'data/manifest.json')
    return {'dataset_sha256':m['csv_sha256'],'config_sha256':digest(ROOT/'experiments/config.json'),
      'code_sha256':digest(__file__),'python':platform.python_version(),'numpy':np.__version__,
      'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'seed':c['seed']}

def development():
    c=load_config(); start=time.monotonic(); d=load_data(c)
    models, result=train_development(c,d)
    path=ROOT/'experiments/development_models.joblib'
    joblib.dump(models,path)
    result['local_models_sha256']=digest(path)
    result['provenance']=provenance(c); result['elapsed_seconds']=time.monotonic()-start
    write_json(ROOT/'experiments/validation_metrics.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

def final_test():
    """Called only after independent QA + coordinator authorization. No tuning."""
    c=load_config()
    frozen=read_json(ROOT/'experiments/validation_metrics.json')
    if frozen['provenance']!=provenance(c): raise ValueError('Config/code/dependencies differ from frozen validation')
    dest=ROOT/'experiments/RUN-001'
    if dest.exists(): raise FileExistsError('RUN already exists; preserve result, do not overwrite')
    start=time.monotonic()
    # Only load the local artifact generated by development; no post-selection fit.
    path=ROOT/'experiments/development_models.joblib'
    if digest(path)!=frozen['local_models_sha256']: raise ValueError('Local model artifact differs')
    models=joblib.load(path)
    d=load_data(c,final=True); test=d.iloc[c['validation_stop']:]
    X=make_features(test); y=target(test)
    metrics={}; scores={}
    for name,model in models.items():
        p=model.predict_proba(X)[:,1]; scores[name]=p
        metrics[name]=evaluate(y,p,test.index,frozen['thresholds'][name],c)
    dest.mkdir(parents=True)
    result={'scope':'final_holdout','run_id':'RUN-001','winner_from_validation':frozen['winner'],
      'models':metrics,'provenance':provenance(c),'elapsed_seconds':time.monotonic()-start}
    write_json(dest/'metrics.json',result)
    winner=frozen['winner']; p=scores[winner]; order=rank_indices(p,test.index,c['seed'])
    pd.DataFrame({'rank':np.arange(1,len(y)+1),'score':p[order]*100,'observed_target':y[order]}).to_csv(dest/'predictions.csv',index=False)
    plots(y,scores,test.index,c,dest)
    print(json.dumps(result,ensure_ascii=False,indent=2))

def plots(y,scores,indices,c,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for kind in ('roc','pr','gains','reliability'):
        fig,ax=plt.subplots(figsize=(7,4))
        for name,p in scores.items():
            if kind=='roc':
                x,v,_=roc_curve(y,p); labels=('Taxa de falsos positivos','Taxa de verdadeiros positivos')
            elif kind=='pr':
                v,x,_=precision_recall_curve(y,p); labels=('Recall','Precisão')
            elif kind=='reliability':
                rows=reliability(y,p,c['evaluation']['reliability_bins']); x=[r['mean_score'] for r in rows]; v=[r['observed_rate'] for r in rows]; labels=('Estimativa média','Taxa observada')
            else:
                order=rank_indices(p,indices,c['seed']); x=np.arange(len(y)+1)/len(y)
                v=np.r_[0,np.cumsum(y[order])]/y.sum(); labels=('Fração de registros priorizados','Fração de positivos capturados')
            ax.plot(x,v,label=name)
        if kind in ('roc','gains','reliability'): ax.plot([0,1],[0,1],'--',color='gray',label='Calibração perfeita' if kind=='reliability' else 'Referência aleatória')
        else: ax.axhline(y.mean(),ls='--',color='gray',label='Prevalência')
        ax.set(xlabel=labels[0],ylabel=labels[1],title='Holdout temporal — '+kind.upper(),xlim=(0,1),ylim=(0,1.02))
        ax.legend(); fig.tight_layout(); fig.savefig(dest/(kind+'.png'),dpi=150); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['development','final'],default='development')
    ap.add_argument('--qa-approved',action='store_true',help='Only use after independent QA authorization')
    args=ap.parse_args()
    if args.stage=='final':
        if not args.qa_approved: ap.error('Final requires independent QA and --qa-approved')
        final_test()
    else: development()
if __name__=='__main__': main()
