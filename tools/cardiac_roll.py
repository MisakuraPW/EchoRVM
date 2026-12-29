"""Bounded PAH descriptors from observed chamber-class areas only."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import cardiac_shape as src
from tools.cardiac_shape import NAME,OLD,core,data,bind,load,digest,metrics,SpatialExit


class Reader:
    def __init__(self):
        self.n = 0
        self.tail = deque(maxlen=3)
        self.share = np.zeros(4)
        self.s = np.zeros(4)
        self.gram = np.zeros((4,4))
        self.delta = np.zeros(4)
        self.energy = np.zeros(4)
        self.cross = np.zeros((4,4))
        self.reports = []
        self.total = None

    def update(self,area):
        self.tail.append(area)
        x = np.log(np.mean(self.tail,axis=0)+1e-4)
        self.share += area/max(area.sum(),1e-10)
        self.s += x
        self.gram += np.outer(x,x)
        if self.n:
            d = x-self.last
            self.delta += d
            self.energy += d*d
            self.cross += np.outer(x,d)
        else:
            self.first = x
        self.last = x
        self.n += 1

    def features(self):
        i,j = np.triu_indices(4,1)
        mu = self.s/self.n
        cov = self.gram/self.n-np.outer(mu,mu)
        var = np.maximum(cov.diagonal(),0)
        var[var<1e-12] = 0
        denom = np.sqrt(var[i]*var[j])
        corr = np.divide(cov[i,j],denom,out=np.zeros(6),where=denom>0)
        # The numerator starts at t=2; the prefix mean includes its first frame.
        sq = np.maximum(self.n*var-(self.first-mu)**2,0)
        norm = np.sqrt((sq[i]+sq[j])*(self.energy[i]+self.energy[j]))
        c = self.cross-np.outer(mu,self.delta)
        direction = np.divide(c[i,j]-c[j,i],norm,out=np.zeros(6),where=norm>1e-10)
        return np.concatenate([self.share/self.n,np.sqrt(var),corr,direction])

    def push(self,net,frames,areas,end):
        for row in areas.cpu().double().numpy():
            self.update(row.copy())
        block = frames.sum(1)
        self.total = block if self.total is None else self.total+block
        if end or self.n>=48:
            g = self.total/self.n
            self.reports.append((self.n,self.features(),net['PAH'](g).item(),net['ASD'](g).item()))


def weights(n):
    return [1.] if n==1 else [.5/(n-1)]*(n-1)+[.5]


def collect(net,layer,rows,field):
    samples = []
    for r in rows:
        series = src.video(net,layer,r,field,Reader())
        labels = {}
        for task,keys in r['links']['task_members'].items():
            vals = {int(Path(r['records'][k]['source']).parent.name==task) for k in keys}
            assert len(vals)==1
            labels[task] = vals.pop()
        common = r['records'][r['key']]['thw'][1:]==[600,800]
        samples.append((series,labels,common))
    return samples


def fit(samples):
    x,y,w = [],[],[]
    for series,labels,_ in samples:
        for row,weight in zip(series,weights(len(series)),strict=True):
            x.append(row[1])
            y.append(labels['PAH'])
            w.append(weight)
    center = np.average(x,axis=0,weights=w)
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=w)).clip(1e-6)
    model = LogisticRegression(C=.05,max_iter=500).fit((x-center)/scale,y,sample_weight=w)
    return dict(center=center.tolist(),scale=scale.tolist(),weight=model.coef_[0].tolist(),
                bias=model.intercept_[0],cases=len(samples),reports=len(y))


def evaluate(samples,state):
    def compare(ids,t=None):
        if not ids:return None
        rows = [s[-1] if t is None else next(v for v in s if v[0]==t) for s,_,_ in ids]
        x = np.stack([v[1] for v in rows])
        y = [a['PAH'] for _,a,_ in ids]
        z = ((x-state['center'])/state['scale'])@state['weight']+state['bias']
        p = np.array([r[2] for r in rows])
        f = (2/(1+np.exp(-p))+1/(1+np.exp(-z)))/3
        logit = np.log(f.clip(1e-12))-np.log((1-f).clip(1e-12))
        return {k:metrics(y,v) for k,v in [('parent',p),('roll',z),('fusion',logit)]}
    def until(t):
        return [v for v in samples if v[0][-1][0]>=t]
    asd = [(a['ASD'],s[-1][3]) for s,a,_ in samples if 'ASD' in a]
    return dict(all=compare(samples),common=compare([v for v in samples if v[2]]),
                ASD=metrics(*zip(*asd)) if asd else None,
                prefix={str(t):compare(until(t),t) for t in (48,64,80,96,128)},
                fixed96={str(t):compare(until(96),t) for t in (48,64,80,96)})


def run(args):
    smoke = args.mode=='smoke'
    torch.set_num_threads(1)
    core.cv2.setNumThreads(1)
    root = args.dest/'smoke' if smoke else args.dest
    root.mkdir(parents=True,exist_ok=True)
    read = lambda p:json.loads(p.read_text())
    shape = args.exits/'shape'
    prev = read(shape/'plan.json')
    prior = read(shape/'VAL_LOCK.json')
    assert prior['identity']==digest(prev) and prior['val']==core.file_hash(shape/'val.json')
    field = prev['field']
    assert field==(prev['local']['dice']>=prev['plain']['dice']+.002)
    path = args.exits/('field' if field else 'semantic')/NAME/'ckpt/best.pt'
    selected = prev['local'] if field else prev['plain']
    parent = args.source/NAME
    splits = data.cohorts(NAME)
    assert data.summary(splits)==read(parent/'result/plan.json')['split']
    plan = dict(smoke=smoke,source=prev,shape_lock=prior,C=.05,
                code=[core.file_hash(f) for f in (__file__,src.__file__,core.__file__,src.native_field.__file__)])
    bind(root/'plan.json',plan)
    if (root/'DONE.json').exists():return
    bb,_,_ = core.load_final_model(core.ZERO,{},42)
    net = core.heads(bb,NAME)
    net.load_state_dict(load(parent/'ckpt/ft_selected.pt',OLD,prev['parent']['identity'],19))
    layer = SpatialExit(5).cuda()
    layer.load_state_dict(load(path,selected['sha'],selected['identity'],selected['epoch']))
    net.eval()
    layer.eval()
    def get(split):
        return collect(net,layer,splits[split][:32] if smoke else splits[split],field)
    if not (root/'VAL_LOCK.json').exists():
        start = time.monotonic()
        train = get('train')
        state = fit(train)
        val = evaluate(train if smoke else get('val'),state)
        val['seconds_with_training'] = time.monotonic()-start
        p,f = val['all']['parent'],val['all']['fusion']
        keep = False
        if not smoke:
            old = read(shape/'val.json')
            assert abs(old['all']['parent']['bce']-p['bce'])<1e-5
            assert abs(old['ASD']['bce']-val['ASD']['bce'])<1e-5
            k = old['all']['fusion']
            shape_ok = not prior['keep'] or (f['auc']>=k['auc'] and f['bce']<=k['bce'])
            keep = shape_ok and f['auc']>=p['auc']+.01 and f['bce']<=p['bce']
        core.save(root/'val.json',val)
        bind(root/'VAL_LOCK.json',dict(identity=digest(plan),val=core.file_hash(root/'val.json'),
                                      state=state,keep=keep))
    lock = read(root/'VAL_LOCK.json')
    assert lock['identity']==digest(plan) and lock['val']==core.file_hash(root/'val.json')
    if not smoke:
        core.save(root/'test.json',evaluate(get('test'),lock['state']))
    core.save(root/'DONE.json',{k:core.file_hash(root/(k+'.json')) for k in
              ['plan','val','VAL_LOCK']+([] if smoke else ['test'])})


if __name__=='__main__':
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    for k in ('source','exits','dest'):
        cli.add_argument(k,type=Path)
    cli.add_argument('mode',choices=['smoke','run'])
    run(cli.parse_args())
