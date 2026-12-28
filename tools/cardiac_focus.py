"""Fixed TRAIN-derived field of view, joint CardiacNet EMA adaptation."""
import argparse
import collections
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import cohort_detail as detail, full_cohorts as data, run_full_cohort as core
from tools.cohort_classification import metrics
from tools.gems_stable import batches
from tools.run_cardiac_ce import NAME, SSL, bind, digest, load

BOX = (36,44,144,144)
TASKS = ('PAH','ASD')


def crop(x):
    y,j,h,w = BOX
    return x[...,y:y+h,j:j+w]


def canvas(logits):
    y,x,h,w = BOX
    out = logits.new_zeros((len(logits),5,224,224))
    out[:,1:] = -10000.
    crop(out).copy_(F.interpolate(logits,(h,w),mode='bilinear',align_corners=False))
    return out


def prepare(rows,smoke,training):
    root = data.CACHE/NAME
    targets = {t['key']:t for t in data.lines(root/'native_targets/index.jsonl')}
    cases = core.cases(NAME,rows)
    if smoke:
        cases = ([c for c in cases if c[0]['masks'] and 'ASD' in c[0]['cls']][:6]+
                 [c for c in cases if not c[0]['masks']][:2])
    videos = []
    counts = collections.Counter()
    total,kept = np.zeros(5,np.int64),np.zeros(5,np.int64)
    for case in cases:
        r, = case
        record = r['records'][r['key']]
        meta = record['outputs']['224']
        gray = np.load(root/meta['rel'],mmap_mode='r',allow_pickle=False)
        assert gray.dtype==np.float16 and gray.shape==(record['thw'][0],224,224)
        r['pixels'] = gray
        masks = detail.unique(detail.native(r,targets),counts)
        valid = {t:y for t,y in masks.items() if detail.complete(y)}
        counts['nonempty'] += len(masks)
        counts['complete'] += len(valid)
        counts['labelled'] += int(bool(valid))
        fit = meta['fit_yxhw']
        gray112 = np.stack([cv2.resize(frame.astype(np.float32),(112,112),
                                        interpolation=cv2.INTER_AREA) for frame in crop(gray)])
        assert 0<=gray112.min()<=gray112.max()<=1
        small,full = {},[]
        for t,y in valid.items():
            truth = detail.target(y,fit)
            total += np.bincount(truth.ravel(),minlength=5)
            kept += np.bincount(crop(truth).ravel(),minlength=5)
            m = cv2.resize(crop(truth),(112,112),interpolation=cv2.INTER_NEAREST_EXACT)
            # Even completely missed annotations remain scored on the full canvas.
            if training and not m.any():
                counts['no_visible_target'] += 1
                continue
            small[t] = m
            full.append(truth)
        videos.append(dict(key=r['key'],pixels=gray112.astype(np.float16),cls=r['cls'],
                           masks=small,fit=fit,full=None if training else full,
                           native=None if training else list(valid.values()),
                           common=record['thw'][1:]==[600,800]))
    counts['groups'] = len(videos)
    return videos,dict(counts=counts,total=total[1:].tolist(),retained=kept[1:].tolist())


def terms(net,row,epoch):
    seed = hashlib.sha256(f"focus:42:{epoch}:{row['key']}".encode()).digest()
    rng = random.Random(seed)
    gray = row['pixels'].astype(np.float32)
    gray *= rng.uniform(.9,1.1)
    gray += rng.uniform(-.02,.02)
    feat,_,z,y = core.trajectory(net,dict(row,pixels=gray.clip(0,1)),epoch+50)
    losses = {}
    for task,target in row['cls'].items():
        logit = net[task](feat).float().squeeze()
        losses[task] = F.binary_cross_entropy_with_logits(logit,logit.new_tensor(float(target)))/.693
    if z is not None:
        gt = F.one_hot(y.long(),5).movedim(-1,1).float()[:,1:]
        p = z.softmax(1)[:,1:]
        area = gt.sum((2,3))
        dice = (2*(gt*p).sum((2,3))+1e-5)/(area+p.sum((2,3))+1e-5)
        losses['seg'] = core.supervised_seg_loss(z,y,dice,area>0,True)/.25
    return losses


def weighted(parts,den):
    return sum(value*(.5 if task=='ASD' else 1.)/den[task] for task,value in parts.items())


def train_epoch(net,ema,train,opt,epoch):
    net.train()
    torch.manual_seed(4200+epoch)
    groups = list(batches(train,epoch+50))
    steps = len(groups)
    values = collections.defaultdict(list)
    for i,group in enumerate(groups):
        progress = (epoch-1+i/steps)
        scale = min(1.,progress+1/steps) if progress<1 else .1+.45*(1+math.cos(math.pi*(progress-1)/29))
        for param,rate in zip(opt.param_groups,[1.5e-5,6e-5],strict=True):
            param['lr'] = scale*rate
        den = collections.Counter(t for r in group for t in r['cls'])
        den['seg'] = sum(bool(r['masks']) for r in group)
        opt.zero_grad(set_to_none=True)
        for r in group:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                parts = terms(net,r,epoch)
            weighted(parts,den).backward()
            for k,v in parts.items():
                values[k].append(v.item())
        assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
        opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),net.parameters(),strict=True):
                if b.requires_grad:
                    a.lerp_(b,1-2**(-1/steps))
            for a,b in zip(ema.buffers(),net.buffers(),strict=True):
                a.copy_(b)
    return dict(updates=steps,train={k:[len(v),float(np.mean(v))] for k,v in values.items()})


@torch.no_grad()
def evaluate(net,rows,native=False,common=False):
    groups = []
    scores = collections.defaultdict(list)
    for r in rows:
        feat,_,z,_ = core.trajectory(net,r,0)
        for task,target in r['cls'].items():
            logit = net[task](feat).item()
            scores[task].append((target,logit))
            if common and task=='PAH' and r['common']:
                scores['PAH600'].append((target,logit))
        if z is not None:
            assert len(z)==len(r['full'])==len(r['native'])
            gt = torch.as_tensor(np.stack(r['full']),device=z.device)
            groups.append([(gt,canvas(z),gt,r['fit'],r['native'])])
    result = {k:metrics(*zip(*v)) for k,v in scores.items()}
    result['grid224'] = detail.score(None,groups)
    if native:
        result['native'] = detail.score(None,groups,True)
    return result


def rank(val):
    return .65*val['grid224']['dice']+.25*val['PAH']['auc']+.10*val['ASD']['auc']


def run(args):
    smoke = args.mode=='smoke'
    root = args.dest/'smoke' if smoke else args.dest
    result,ckpt = root/'result',root/'ckpt'
    for folder in (result,ckpt):
        folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    source = args.source/NAME
    read = lambda p:json.loads(p.read_text())
    parent = read(source/'result/VAL_LOCK.json')
    plan = read(source/'result/plan.json')
    assert not plan['smoke'] and parent['identity']==digest(plan) and plan['ssl_source']==SSL
    splits = data.cohorts(NAME)
    assert data.summary(splits)==plan['split']
    protocol = dict(parent=parent,smoke=smoke,seed=42,box=list(BOX),minimum=1000,epochs=30,patience=9,
                    selection='.65 full 224 Dice + .25 PAH AUC + .10 ASD AUC, EMA only',
                    code=[core.file_hash(f) for f in (__file__,core.__file__,data.__file__,detail.__file__,
                          sys.modules[batches.__module__].__file__,sys.modules[metrics.__module__].__file__)])
    bind(result/'plan.json',protocol)
    if (result/'DONE.json').exists():
        return
    stamp = digest(protocol)
    base,_,_ = core.load_final_model(core.ZERO,{},42)
    net = core.heads(base,NAME)
    selected = parent['finetuning']
    net.load_state_dict(load(source/'ckpt/ft_selected.pt',selected['sha'],parent['identity'],selected['epoch']))
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW([dict(params=base.parameters()),
        dict(params=[p for k,p in net.named_parameters() if not k.startswith('backbone.')])],weight_decay=.01)
    lock = result/'VAL_LOCK.json'
    best = ckpt/'best.pt'
    if not lock.exists():
        train,counts = prepare(splits['train'],smoke,True)
        core.save(result/'training_counts.json',counts)
        assert smoke or (len(train)==376 and counts['counts']['complete']==1143)
        val,coverage = prepare(splits['train' if smoke else 'val'],smoke,False)
        resume = ckpt/'resume.pt'
        history,chosen,highest = [],0,-1.
        if resume.exists():
            saved = torch.load(resume,map_location='cpu',weights_only=False)
            assert saved['identity']==stamp
            net.load_state_dict(saved['net'])
            ema.load_state_dict(saved['ema'])
            opt.load_state_dict(saved['opt'])
            history,chosen,highest = saved['history'],saved['chosen'],saved['highest']
            del saved
        while len(history)<(1 if smoke else 30) and len(history)-chosen<9:
            epoch = len(history)+1
            t = time.monotonic()
            entry = train_epoch(net,ema,train,opt,epoch)
            measurement = evaluate(ema,val)
            score = measurement['grid224']['dice'] if smoke else rank(measurement)
            if score>highest:
                chosen,highest = epoch,score
                core.save(best,dict(model=ema.state_dict(),identity=stamp,epoch=epoch))
            entry.update(epoch=epoch,selected=chosen,score=score,val=measurement,seconds=time.monotonic()-t)
            print(epoch,chosen,score,measurement['grid224']['dice'],entry['seconds'],flush=True)
            history.append(entry)
            core.save(result/'history.json',history)
            core.save(resume,dict(net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                                  identity=stamp,highest=highest,chosen=chosen,history=history))
        sha = core.file_hash(best)
        ema.load_state_dict(load(best,sha,stamp,chosen))
        measurement = evaluate(ema,val,True,True)
        assert measurement['grid224']==history[chosen-1]['val']['grid224']
        core.save(result/'val.json',dict(coverage=coverage,**measurement))
        bind(lock,dict(identity=stamp,epoch=chosen,sha=sha,val=core.file_hash(result/'val.json')))
        del train,val
    decision = read(lock)
    assert decision['identity']==stamp and decision['val']==core.file_hash(result/'val.json')
    ema.load_state_dict(load(best,decision['sha'],stamp,decision['epoch']))
    if not smoke:
        test,coverage = prepare(splits['test'],False,False)
        core.save(result/'test.json',dict(coverage=coverage,**evaluate(ema,test,True)))
    files = ['plan','training_counts','history','val','VAL_LOCK']+([] if smoke else ['test'])
    core.save(result/'DONE.json',{k:core.file_hash(result/(k+'.json')) for k in files})


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('mode',choices=['smoke','run'])
    run(parser.parse_args())
