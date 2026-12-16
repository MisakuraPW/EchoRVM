"""Paired per-patient estimates. Only the locked endpoint invokes this on TEST."""
import csv
from pathlib import Path
import numpy as np


def read_table(directory):
    with (Path(directory)/'paired.csv').open(encoding='utf-8-sig') as f:
        rows = sorted(csv.DictReader(f),key=lambda r:r['case'])
    if not rows or len(rows)!=len({r['case'] for r in rows}):
        raise ValueError('Need one row per patient')
    return rows


def paired(a,b,seed=20261215):
    delta = np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    if delta.ndim==1:
        delta = delta[:,None]
    if not np.isfinite(delta).all() or not len(delta):
        raise ValueError('Missing matched observations')
    rng = np.random.default_rng(seed)
    # Matrix of patient resampling counts preserves pairing across all metrics.
    out = []
    for _ in range(50):
        n = len(delta)
        draws = rng.integers(0,n,(100,n))
        counts = np.bincount((draws+n*np.arange(100)[:,None]).ravel(),minlength=n*100)
        out.append((counts.reshape(100,n) @ delta)/n)
    lo,hi = np.percentile(np.vstack(out),[2.5,97.5],axis=0)
    return np.stack([np.mean(a,axis=0).reshape(-1),np.mean(b,axis=0).reshape(-1),
                     delta.mean(0),lo,hi],axis=1)


def features(rows,mode,h):
    errors = np.array([[float(r[f'{mode}_{t}'])-float(r['target']) for t in range(64,h+1,16)] for r in rows])
    first = errors[:,:5]
    metrics = {f'read_{t}':v for t,v in zip(range(64,h+1,16),errors.T)}
    metrics.update(mean5=first.mean(1),ends_64_128=first[:,[0,4]].mean(1))
    values = {}
    for key,e in metrics.items():
        values[key+'_mae'] = abs(e)
        values[key+'_bias'] = e
    values.update(instant_2_5_mae=abs(first[:,1:]).mean(1),sd5=first.std(1),
                  cancellation5=abs(first).mean(1)-abs(first.mean(1)),
                  shift_64_last=errors[:,-1]-errors[:,0])
    return values


def compare_rows(left,right,a='continuous',b='reset'):
    if [(r['case'],r['target'],r['horizon']) for r in left]!=[(r['case'],r['target'],r['horizon']) for r in right]:
        raise ValueError('Unmatched patient/target/horizon')
    results = []
    for h in (128,192,256):
        for group,lower,upper in [('all',-np.inf,np.inf),('under40',-np.inf,40),('40to50',40,50),('50plus',50,np.inf)]:
            idx = [i for i,r in enumerate(left) if int(r['horizon'])>=h and lower<=float(r['target'])<upper]
            if not idx:
                continue
            x,y = (features([rows[i] for i in idx],mode,h) for rows,mode in [(left,a),(right,b)])
            stats = paired(np.stack(list(x.values()),1),np.stack(list(y.values()),1))
            for key,(v,w,d,lo,hi) in zip(x,stats):
                results.append(dict(horizon=h,group=group,n=len(idx),metric=key,left=v,right=w,
                                    delta=d,lo=lo,hi=hi))
    return results


def timings(data):
    result = {}
    for kind in ('reset','continuous'):
        rows = data[kind]
        t = np.array([r['ms'] for r in rows]).reshape(-1,5)
        result[kind] = dict(peak_allocated=max(r['peak_bytes'] for r in rows),
             carried_bytes=max(r['persistent_bytes'] for r in rows) if kind=='continuous' else 0,
             first=np.percentile(t[:,0],[50,95]).tolist(),next=np.percentile(t[:,1:],[50,95]).tolist(),
             total=np.percentile(t.sum(1),[50,95]).tolist())
    return result
