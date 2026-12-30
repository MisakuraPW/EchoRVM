"""G-PairRead: fixed, group-weighted log-area residual on frozen G-Adapt beats."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import gems_biplane as bi, unified_candidates as q, unified_cr as u

BASE = q.FS/'g_adapt_v1_80'
ROOT = q.FS/'g_pair_read_v1'
PRIOR = q.FS/'cardiac_native_loss_v1'
VIEWS = ('A2CH','A4CH')
GEOM = 'geometry_with_fallback'


def features(pair, accepted):
    if pair is None or not accepted:
        return None
    values = np.asarray([v[0] for v in accepted],float)
    smooth = np.asarray([v[1:] for v in accepted],float)
    assert np.array_equal(np.median(values,axis=0),pair)
    areas = values[:,:,0]
    if not all(np.isfinite(a).all() and (a>0).all() for a in (areas,smooth)):
        return None
    logamp = np.log(areas[:,0]/areas[:,1])
    center = np.median(logamp)
    original = np.log(pair[0,0]/pair[1,0])
    smooth_amp = np.median(np.log(smooth[:,0]/smooth[:,1]))
    return np.array([center,original-center,np.median(abs(logamp-center)),smooth_amp-center])


def fit(groups):
    # Each group has unit mass, shared by its records and then by their views.
    x,y,w = [],[],[]
    for records in groups:
        usable = [[item for item in rec if item[1] is not None] for rec in records]
        usable = [rec for rec in usable if rec]
        for record in usable:
            for _,feat,target in record:
                x.append(feat)
                y.append(target-feat[0])
                w.append(1/(len(usable)*len(record)))
    assert x
    x,y,w = map(np.asarray,(x,y,w))
    w = w/w.sum()
    mean = w@x
    scale = np.sqrt(w@(x-mean)**2)
    scale[np.ptp(x,axis=0)==0] = 0
    z = np.divide(x-mean,scale,out=np.zeros_like(x),where=scale>0)
    bias = float(w@y)
    gram = (z.T*w)@z
    beta = np.linalg.solve(gram+.1*np.eye(4),z.T@(w*(y-bias)))
    return dict(mean=mean.tolist(),scale=scale.tolist(),bias=bias,beta=beta.tolist())


def corrected(feat,model):
    if feat is None:
        return None
    scale = np.asarray(model['scale'])
    z = np.divide(feat-model['mean'],scale,out=np.zeros(4),where=scale>0)
    value = float(feat[0]+z@model['beta']+model['bias'])
    return max(0.,value) if np.isfinite(value) else None


def substitute(pair,feat,model):
    value = corrected(feat,model)
    if value is None:
        return pair
    # Keep both measured axes and A_large. Only the within-view ratio changes.
    adjusted = pair.copy()
    adjusted[1,0] = pair[0,0]*np.exp(-value)
    return adjusted


def folds(n):
    assert n>=5
    return np.array_split(np.random.default_rng(42).permutation(n),5)


def oof(groups):
    errors = []
    for held in folds(len(groups)):
        model = fit([g for i,g in enumerate(groups) if i not in held])
        for i in held:
            records = []
            for record in groups[i]:
                terms = []
                for old,f,target in record:
                    v = corrected(f,model)
                    terms.append(np.array([old,old if f is None else f[0],old if v is None else v])-target)
                records.append(np.mean(np.abs(terms),axis=0))
            errors.append(np.mean(records,axis=0))
    return dict(zip(('old','paired','ridge'),np.mean(errors,axis=0).tolist()))


def infer(net,layer,rows):
    keys = {r['key'] for r in rows}
    index = {v['key']:v for v in u.data.lines(u.data.PRIVATE/'index.jsonl') if v['key'] in keys}
    cache = {}
    counts = Counter(videos=len(rows),invalid_features=0,no_beats=0)
    for r in rows:
        key = r['key']
        info = index[key]
        assert key not in cache and info['view'] in VIEWS
        # Deliberately pass only video data and fit, never cycle or annotation times.
        accepted = []
        video = dict(fit=r['fit'],pixels=u.data.video(r))
        direct,pair = bi.cine(net,layer,video,dict(outputs=info['outputs'],fps=info['fps']),
                              accepted=accepted)
        feat = features(pair,accepted)
        cache[key] = (direct,info['view'],pair,feat)
        counts['no_beats'] += int(pair is None)
        counts['invalid_features'] += int(pair is not None and feat is None)
        counts['beats'] += len(accepted)
    return cache,index,dict(counts)


def cycles(path,keys):
    with path.open('rb') as stream:
        yield from selected_records(stream,keys)


def selected_records(stream,keys):
    for raw in stream:
        ids = [s.decode() for s in re.findall(rb'"cine"\s*:\s*"([0-9a-f]+)"',raw)]
        if not any(s in keys for s in ids):
            continue
        assert all(s in keys for s in ids)
        record = json.loads(raw)
        assert len(ids)==len(record['views'])
        yield record


def train(net,layer,rows):
    first = set(list(dict.fromkeys(r['group'] for r in rows))[:12])
    cache,index,counts = infer(net,layer,[r for r in rows if r['group'] in first])
    assert counts['beats'] and all(torch.isfinite(v[0]) for v in cache.values())
    print('TRAIN smoke',counts,flush=True)
    rest,more,extra = infer(net,layer,[r for r in rows if r['group'] not in first])
    cache.update(rest)
    index.update(more)
    combined = Counter(counts)
    combined.update(extra)
    counts = dict(combined)
    assert len(cache)==len(rows)
    group = {r['key']:r['group'] for r in rows}
    t = u.data.PRIVATE/'targets'
    masks = np.load(t/'masks224.npy',mmap_mode='r')
    matched = defaultdict(list)
    eligible = 0
    for r in cycles(t/'cycles.jsonl',cache):
        views = r['views']
        if set(views)!=set(VIEWS) or not r['has_consistent_ef'] or not r['mask_check_all']:
            continue
        eligible += 1
        keys = [views[k]['cine'] for k in VIEWS]
        assert group[keys[0]]==group[keys[1]]
        if any(cache[k][2] is None for k in keys):
            continue
        record = []
        for view,k in zip(VIEWS,keys):
            _,actual,pair,feat = cache[k]
            assert view==actual
            fit_yxhw = index[k]['outputs']['224']['fit_yxhw']
            ed,es = [bi.shape(masks[views[view][phase]['target_row0']],fit_yxhw)[0]
                     for phase in ('ED','ES')]
            assert ed>0 and es>0 and pair[1,0]>0
            record.append((np.log(pair[0,0]/pair[1,0]),feat,np.log(ed/es)))
        matched[group[keys[0]]].append(record)
    assert eligible==161
    groups = list(matched.values())
    return dict(model=fit(groups),oof_mae=oof(groups),counts=counts,eligible=eligible,
                paired_records=sum(map(len,groups)),groups=len(groups))


def compare(rows,cache,model,coeff):
    # Attach labels only for scoring after the full-cine predictions are fixed.
    t = u.data.PRIVATE/'targets'
    labels = np.load(t/'ef_pct.npy',mmap_mode='r')
    entries = defaultdict(list)
    for record in cycles(t/'cycles.jsonl',cache):
        if record['has_consistent_ef'] and np.isfinite(labels[record['source_row0']]):
            for view,meta in record['views'].items():
                k = meta['cine']
                assert cache[k][1]==view
                entries[k].append((record['key'],float(labels[record['source_row0']])))
    by_group = defaultdict(list)
    for r in rows:
        by_group[r['group']].append(r['key'])
    old,new,flags,coverage = [],[],[],[]
    for keys in by_group.values():
        before,after = defaultdict(list),defaultdict(list)
        for k in keys:
            direct,view,pair,feat = cache[k]
            adjusted = substitute(pair,feat,model)
            for cycle,y in entries[k]:
                before[cycle].append((direct,y,view,pair))
                after[cycle].append((direct,y,view,adjusted))
        if not before:
            continue
        x,f = bi.record_predictions(before,coeff)
        z,g = bi.record_predictions(after,coeff)
        assert f==g and np.array_equal(x[:,:2],z[:,:2])
        old.append(x)
        new.append(z)
        flags.extend(f)
        coverage.append(all(f))
    def stats(a):
        return dict(bi.summarize(a,coverage),records=len(flags),covered_records=sum(flags))
    return stats(old),stats(new)

def gate(new,old,public_fusion):
    return (new['fusion']['mae']<=min(old['fusion']['mae'],public_fusion)-.20+1e-12
            and new['fusion']['mae']<old['direct']['mae']
            and new[GEOM]['mae']<old[GEOM]['mae']
            and new['direct']==old['direct'] and new['covered_records']==old['covered_records']
            and new['covered']==old['covered'])


def replay(expected,actual):
    if isinstance(expected,dict):
        assert set(expected)==set(actual)
        for key in expected:
            replay(expected[key],actual[key])
    elif isinstance(expected,int):
        assert expected==actual
    else:
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-4)


def parent():
    assert q.sha(BASE/'COMPLETE.json')=='ad7d23ba3637673cd00440e699d388fc89d1a1624a16968ee221a91661bb20f3'
    receipt = q.read(BASE/'COMPLETE.json')
    for k,v in receipt['files'].items():
        if not k.endswith(('test.json','DONE.json')):
            assert q.sha(BASE/k)==v
    p = q.read(BASE/'bi/plan.json')
    s = q.read(BASE/'stable/result/VAL_LOCK.json')
    d = q.read(BASE/'detail/GEMS_LV/result/VAL_LOCK.json')
    assert p['source']['finetuning']==s and p['exit_lock']==d and p['detail']
    assert s['epoch']==28 and s['sha']==q.sha(BASE/'stable/ckpt/best.pt')
    assert d['epoch']==27 and d['sha']==q.sha(BASE/'detail/GEMS_LV/ckpt/best.pt')
    assert p['coeff']['n']==161 and u.core.file_hash(u.core.ZERO)==u.core.SHA
    u.data.PRIVATE = q.PRIVATE/'cache/GEMS_LV'
    assert q.sha(u.data.PRIVATE/'DONE.json')==u.GEMS
    meta = q.read(u.data.PRIVATE/'DONE.json')
    for key in ('index.jsonl','groups.jsonl'):
        assert q.sha(u.data.PRIVATE/key)==meta['files'][key]
    splits = u.data.cohorts(q.GEMS,images_only=True)
    summary = u.data.summary(splits)
    plan = q.read(BASE/'base/GEMS_LV/result/plan.json')
    assert all(plan['split'][k]==v for k,v in summary.items())
    public = q.V1/'bi'
    assert q.sha(public/'val.json')==q.read(public/'VAL_LOCK.json')['val']
    public_mae = q.read(public/'val.json')['fusion']['mae']
    assert np.isfinite(public_mae)
    return p,splits,public_mae


def models(p):
    base,_,_ = u.core.load_final_model(u.core.ZERO,{},42)
    net = u.core.heads(base.cuda(),q.GEMS)
    layer = bi.Detail(2).cuda()
    for module,folder,lock in [(net,'stable',p['source']['finetuning']),
                               (layer,'detail/GEMS_LV',p['exit_lock'])]:
        module.load_state_dict(u.load(BASE/folder/'ckpt/best.pt',lock['sha'],lock['identity'],lock['epoch']))
        module.eval().requires_grad_(False)
    return net,layer


def evaluate(net,layer,rows,model,coeff,split):
    start = time.monotonic()
    cache,_,counts = infer(net,layer,rows)
    old,new = compare(rows,cache,model,coeff)
    replay(q.read(BASE/'bi'/(split+'.json')),old)
    assert new['n']==old['n']==(20 if split=='val' else 21)
    assert new['direct']==old['direct'] and new['covered_records']==old['covered_records']
    return dict(old=old,new=new,counts=counts,seconds=time.monotonic()-start)


def isolated():
    assert ROOT.resolve()==q.FS.resolve()/ROOT.name and not ROOT.is_symlink()
    if ROOT.exists():
        assert not any(p.is_symlink() for p in ROOT.rglob('*'))
        assert not any(ROOT.iterdir()) or (ROOT/'plan.json').exists()


def previous():
    done = q.read(PRIOR/'COMPLETE.json')
    assert q.sha(PRIOR/'aggregate.tgz')==done['sha']
    assert set(done['files'])=={k+'.json' for k in ('plan','history','training_counts','val','test','VAL_LOCK','DONE')}
    return done['sha']


def seal():
    files = {k+'.json':q.sha(ROOT/(k+'.json')) for k in ('plan','train','val','VAL_LOCK','test')}
    path = ROOT/'aggregate.tgz'
    if not path.exists():
        temp = path.with_suffix('.tmp')
        with tarfile.open(temp,'w:gz') as tf:
            for k in files:
                tf.add(ROOT/k,arcname=k)
        temp.replace(path)
    with tarfile.open(path) as tf:
        assert tf.getnames()==list(files)
        for m in tf:
            assert m.isfile() and hashlib.sha256(tf.extractfile(m).read()).hexdigest()==files[m.name]
    q.bind(ROOT/'COMPLETE.json',dict(sha=q.sha(path),files=files))
    print('SEALED G-PairRead',q.sha(path))


def run():
    import fcntl
    with q.LOCK.open('rb') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = previous()
        q.idle()
        isolated()
        p,splits,public_mae = parent()
        plan = dict(arm='G-PairRead',prerequisite=prior,parent=q.sha(BASE/'COMPLETE.json'),
                    coeff=p['coeff'],public_fusion=public_mae,penalty=.1,seed=42,folds=5,
                    features=['q','u0-q','mad','smooth-q'],fusion=.5,
                    code=[q.sha(Path(f)) for f in (__file__,bi.__file__,u.core.__file__,u.data.__file__)])
        ROOT.mkdir(exist_ok=True)
        q.bind(ROOT/'plan.json',plan)
        if (ROOT/'COMPLETE.json').exists():
            seal()
            return
        bi.cv2.setNumThreads(1)
        net,layer = models(p)
        checkpoint = ROOT/'VAL_LOCK.json'
        if not checkpoint.exists():
            start = time.monotonic()
            if not (ROOT/'train.json').exists():
                report = train(net,layer,splits['train'])
                report.update(identity=q.digest(plan),seconds=time.monotonic()-start)
                q.bind(ROOT/'train.json',report)
            result = q.read(ROOT/'train.json')
            assert result['identity']==q.digest(plan)
            if not (ROOT/'val.json').exists():
                val = evaluate(net,layer,splits['val'],result['model'],p['coeff'],'val')
                q.bind(ROOT/'val.json',val)
            val = q.read(ROOT/'val.json')
            q.bind(checkpoint,dict(identity=q.digest(plan),train=q.sha(ROOT/'train.json'),
                    val=q.sha(ROOT/'val.json'),candidate=gate(val['new'],val['old'],public_mae)))
        lock = q.read(checkpoint)
        assert lock['identity']==q.digest(plan) and lock['train']==q.sha(ROOT/'train.json')
        assert lock['val']==q.sha(ROOT/'val.json')
        if not (ROOT/'test.json').exists():
            test = evaluate(net,layer,splits['test'],q.read(ROOT/'train.json')['model'],p['coeff'],'test')
            q.bind(ROOT/'test.json',test)
        print('VAL decision',lock['candidate'])
        seal()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument('action',choices=['preflight','run'])
    if cli.parse_args().action=='preflight':
        isolated()
        p,splits,public_mae = parent()
        assert not torch.cuda.is_initialized()
        print('CPU only, Stable28 + Detail27; TRAIN videos',len(splits['train']),
              'prior complete:',(PRIOR/'COMPLETE.json').exists())
    else:
        run()
