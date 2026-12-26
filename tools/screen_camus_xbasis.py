"""TRAIN-only 4CH -> 2CH terminal-state screening. Never loads downstream labels as predictors."""
import argparse
import re
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import digest, file_hash, mark_done, verify_done, write_json, run_lock
from research_pipeline import camus_transfer as cam
from tools import run_camus_transfer as v
from utils.checkpoint import atomic_torch_save


def whiten(x):
    c = x.T @ x / len(x)
    values, axes = torch.linalg.eigh(c)
    ridge = .1 * c.diagonal().mean()
    if not ridge > 0:
        raise ValueError('Constant view')
    return (axes / (values.clamp_min(0) + ridge).sqrt()) @ axes.T, axes.flip(1)


def directions(x, y, width):
    wx, pca = whiten(x)
    wy, _ = whiten(y)
    u, _, vh = torch.linalg.svd(wx @ (x.T @ y / len(x)) @ wy, full_matrices=False)
    return wx @ u[:, :width], wy @ vh.T[:, :width], pca[:, :width]


def predict(x, y, q, w):
    a = x @ w
    scale = a.square().mean(0).sqrt().clamp_min(1e-8)
    a = a / scale
    gram = a.T @ a / len(a)
    gram.diagonal().add_(.1 * gram.diagonal().mean())
    return (q @ w / scale) @ torch.linalg.solve(gram, a.T @ y / len(a))


def fold(x, y, train, valid, width):
    mx, my = x[train].mean(0), y[train].mean(0)
    a,b = x[train]-mx,y[train]-my
    q,t = x[valid]-mx,y[valid]-my
    w,r,p = directions(a,b,width)
    def standardized(z):
        return F.normalize(z-z.mean(0),dim=0)
    corr = (standardized(q @ w[:,:8])*standardized(t @ r[:,:8])).sum(0)
    def error(proj):
        return float((predict(a,b,q,proj)-t).square().sum())
    total = float(t.square().sum())
    paired,pca = error(w),error(p)
    return dict(n=len(valid),baseline_sse=total,paired_sse=paired,pca_sse=pca,
                gain=1-paired/total,pca_gain=1-pca/total,correlations=corr.tolist())


def screen(states, width=32):
    if states.ndim!=3 or states.shape[1]!=2 or not torch.isfinite(states).all():
        raise ValueError('Expected finite patient x (2CH,4CH) x feature')
    y,x = F.layer_norm(states.double(),(states.shape[-1],)).unbind(1)
    order = np.random.default_rng(20261221).permutation(len(x))
    parts = np.array_split(order,5)
    rows = [fold(x,y,np.setdiff1d(order,part),part,width) for part in parts]
    def total(key):
        return sum(row[key] for row in rows)
    gain = 1-total('paired_sse')/total('baseline_sse')
    baseline = 1-total('pca_sse')/total('baseline_sse')
    positive = sum(row['gain']>0 for row in rows)
    passed = gain>=.03 and positive>=4 and gain>baseline
    report = dict(folds=rows,n=len(x),seed=20261221,order_hash=digest(order.tolist()),width=width,
                  gain=gain,pca_gain=baseline,positive=positive,eligible=passed,
                  mean_corr=np.mean([row['correlations'] for row in rows],0).tolist(),
                  regularization='0.1 trace/d, normalized ridge coordinates, pooled held-out SSE')
    if not passed:
        return report,None
    centered = x-x.mean(0)
    w,_,_ = directions(centered,y-y.mean(0),width)
    return report,dict(weight=w.T.contiguous().float(),mean=x.mean(0).float(),
                       scale=(centered @ w).square().mean(0).sqrt().clamp_min(1e-8).float())


@torch.no_grad()
def extract(paths, device):
    if len(paths)!=800 or any(p.parent.name!='training' for p in paths):
        raise ValueError('Only the original 400 TRAIN pairs are permitted')
    if len({p.stem[:-4] for p in paths})!=400:
        raise ValueError('Duplicate or incomplete pairs')
    net = cam.model(v.SOURCE,device,align_tail=True).eval()
    data = cam.Cines(paths,device)
    states = torch.empty(len(paths),384)
    for i in range(0,len(paths),16):
        ids,x,lengths,*_ = data.batch(data.by_length[i:i+16])
        tails = []
        cam.forward(net,x,lengths,terminals=tails)
        states[ids] = torch.cat(tails[::-1])[:,0].cpu()
        if i%160==0:
            print('TRAIN views',i+len(ids),len(paths),flush=True)
    return states.reshape(400,2,384),digest(data.stamps)


def main(tag):
    out = v.OUT/'result'/tag
    ckpt = v.OUT/'ckpt'/tag/'basis.pt'
    out.mkdir(parents=True,exist_ok=True)
    with run_lock(out):
        if verify_done(out):
            return
        if file_hash(v.SOURCE)!=v.T6_HASH:
            raise ValueError('T6 changed')
        torch.set_num_threads(2)
        paths = v.prepare(v.DATA,v.OUT/'cache/v1','training',side=112,detail=True)
        states,stamp = extract(paths,'cuda')
        result,basis = screen(states)
        result.update(source=v.T6_HASH,train_stamp=stamp,code=file_hash(__file__),split='training')
        if basis is not None:
            ckpt.parent.mkdir(parents=True,exist_ok=True)
            atomic_torch_save(dict(**basis,source=v.T6_HASH,train_stamp=stamp),ckpt)
            result['basis_hash'] = file_hash(ckpt)
        write_json(out/'screen.json',result)
        mark_done(out,['screen.json'])
        assert verify_done(out)
        print({k:result[k] for k in ('gain','pca_gain','positive','eligible')})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    args = parser.parse_args()
    if not re.fullmatch('camus_xbasis_screen_[0-9_]+',args.tag):
        parser.error('Use an isolated screen tag')
    main(args.tag)
