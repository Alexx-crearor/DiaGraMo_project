"""Enumerate the small site-by-fold assignment space, reusing matching Monte Carlo fits."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
import json
from math import comb, prod

import numpy as np

from p3_common import LOCAL, OUT, ROOT, cohort, csv, sources, write
from permutation import REPLICATES, blocks, measure, shuffled
from shortcut_audit.core import baseline_modules


def main():
    ids,y,_,assignments,splits=cohort()
    site=sources(ids,y,assignments.fold)['id_school_ppp'].fillna('<missing>').to_numpy(str)
    partition=blocks(site,assignments.fold.to_numpy())
    mixed=[cell for cell in partition if len(np.unique(y[cell]))==2]
    n_assign=prod(comb(len(cell),int(y[cell].sum())) for cell in mixed)
    assert n_assign==48
    reuse={}
    for i in range(REPLICATES):
        path=LOCAL/'permutation/id_school_ppp'/f'{i:03}.json'
        record=json.loads(path.read_text())
        label=shuffled(y,partition,1,i)
        reuse[label.tobytes()]=record['metrics']
    with np.load(ROOT/'data/derived/kinematic.npz') as data:
        np.testing.assert_array_equal(data['y'],y)
        x=data['X']
    ev,_=baseline_modules()
    estimator=ev.classifiers(42)['LightGBM']
    preprocessed=[]
    for train,test in splits:
        pipe=ev.build_pipeline('LightGBM',estimator)[:-1].fit(x[train])
        preprocessed.append((train,test,pipe.transform(x[train]),pipe.transform(x[test])))
    def predicts(label,pool):
        def fit(item):
            train,test,xtr,xte=item
            model=ev.classifiers(42)['LightGBM'].fit(xtr,label[train])
            return test,model.predict_proba(xte)[:,1]
        p=np.empty(len(y))
        for at,scores in pool.map(fit,preprocessed):
            p[at]=scores
        return p
    rows,n_reused=[],0
    with ThreadPoolExecutor(max_workers=3) as pool:
        observed=measure(y,predicts(y,pool),site)
        for index,positives in enumerate(product(*(combinations(cell,int(y[cell].sum())) for cell in mixed))):
            label=y.copy()
            for cell,positive in zip(mixed,positives):
                label[cell]=0
                label[list(positive)]=1
            found=reuse.get(label.tobytes())
            if found is None:
                found=measure(label,predicts(label,pool),site)
            else:
                n_reused+=1
            rows.extend(dict(assignment=index,**row) for row in found)
    assert len(rows)==3*n_assign
    summary=[]
    for baseline in observed:
        scope=baseline['scope']
        for metric in ['f1_macro','auc']:
            if metric not in baseline:
                continue
            statistic=baseline[metric]
            sample=np.asarray([row[metric] for row in rows if row['scope']==scope])
            lo,med,hi=np.quantile(sample,[.025,.5,.975])
            summary.append(dict(scope=scope,metric=metric,n=baseline['n'],observed=statistic,q025=lo,q500=med,q975=hi,
                assignments=n_assign,reused=n_reused,exact_upper_p=float(np.mean(sample>=statistic-1e-12))))
    csv(OUT/'PERMUTATION_SITE_EXACT_NULL.csv',rows)
    csv(OUT/'PERMUTATION_SITE_EXACT.csv',summary)
    write(LOCAL/'A_exact.json',dict(status='COMPLETED',assignments=n_assign,reused=n_reused))


if __name__=='__main__':
    main()
