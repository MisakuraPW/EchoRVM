"""EchoNSTE-MI FT3 continuation: short TRAIN windows, full-video equal-logit inference."""
import argparse
import collections
import copy
import csv
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import cohort_classification as cls,run_full_cohort as core
from tools.run_cardiac_ce import bind,digest,load
from tools.gems_stable import batches

FT3 = '22e9554c3beb7469cbc6f2b05f0dd6ec2bcde314a9fe3e27d8ab3b4bebfa5f53'


def window(r,epoch):
    a = r['pixels']
    rng = random.Random(digest(['window',42,epoch,r['key']]))
    start = rng.randint(0,max(0,len(a)-64))
    x = a[start:start+64].astype(np.float32)
    if a.dtype==np.uint8:
        x /= 255
    x *= rng.uniform(.9,1.1)
    return dict(r,pixels=x.clip(0,1))


def logits(net,case,epoch=0):
    values = []
    for r in case:
        # trajectory owns a fresh state and one spatial shift per actual view.
        g,_,_,_ = core.trajectory(net,window(r,epoch) if epoch else r,epoch+50 if epoch else 0)
        values.append(net['NSTEMI'](g).float().squeeze())
    return torch.stack(values)


def objective(z,y):
    target = z.new_tensor(float(y))
    main = F.binary_cross_entropy_with_logits(z.mean(),target)
    if len(z)==1:
        return main
    rest = (z.sum()-z)/(len(z)-1)
    return .75*main+.25*F.binary_cross_entropy_with_logits(rest,target.expand_as(rest))


@torch.no_grad()
def evaluate(net,cases):
    vals = collections.defaultdict(list)
    net.eval()
    for case in cases:
        z = logits(net,case)
        y = case[0]['cls']['NSTEMI']
        vals['all'].append((y,z.mean().item()))
        for r,v in zip(case,z.tolist(),strict=True):
            vals[cls.VIEWS[r['id']]].append((y,v))
    return {k:cls.metrics(*zip(*v)) for k,v in vals.items()}


def train(net,ema,rows,opt,epoch):
    net.train()
    torch.manual_seed(3100+epoch)
    groups = list(batches(rows,3100+epoch))
    n = len(groups)
    total = 0.
    for i,batch in enumerate(groups):
        t = epoch-1+i/n
        lr = 1e-5*((i+1)/n if epoch==1 else .1+.45*(1+math.cos(math.pi*(t-1)/11)))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        for case in batch:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = objective(logits(net,case,epoch),case[0]['cls']['NSTEMI'])
            (loss/len(batch)).backward()
            total += loss.item()
        assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
        opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),net.parameters(),strict=True):
                if b.requires_grad:
                    a.lerp_(b,1-2**(-1/n))
            for a,b in zip(ema.buffers(),net.buffers(),strict=True):
                a.copy_(b)
    return dict(loss=total/len(rows),updates=n,n=len(rows),lr=lr)


def run(args):
    smoke = args.mode=='smoke'
    root = args.dest/'smoke' if smoke else args.dest
    result,ckpt = root/'result',root/'ckpt'
    for folder in (result,ckpt):
        folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(42)
    core.cv2.setNumThreads(1)
    src = args.source/cls.MI
    read = lambda p:json.loads(p.read_text())
    plan = read(src/'result/plan.json')
    parent = read(src/'result/VAL_LOCK.json')
    splits = core.cohorts(cls.MI)
    assert parent['identity']==digest(plan) and parent['finetuning']['sha']==FT3
    assert not plan['smoke'] and core.summary(splits)==plan['split']
    protocol = dict(parent=parent,smoke=smoke,epochs=12,patience=5,seed=42,window=64,
                    selection='minimum VAL BCE then maximum AUC, EMA',
                    code=[core.file_hash(p) for p in (__file__,core.__file__,cls.__file__,
                          sys.modules[batches.__module__].__file__)])
    stamp = digest(protocol)
    bind(result/'plan.json',protocol)
    if (result/'DONE.json').exists():return
    with (cls.FS/cls.MI/'v1/files.csv').open(encoding='utf-8-sig') as f:
        lookup = {r['class_id_filename_group']+'_'+r['view']:cls.view_index(r['view']) for r in csv.DictReader(f)}
    def get(split):
        rows = splits[split]
        if smoke:
            first = list(dict.fromkeys(r['case'] for r in rows))[:6]
            rows = [r for r in rows if r['case'] in first]
        return cls.mi_data(rows,lookup)
    bb,_,_ = core.load_final_model(core.ZERO,{},42)
    net = core.heads(bb,cls.MI)
    net.load_state_dict(load(src/'ckpt/ft_selected.pt',FT3,parent['identity'],3))
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=1e-5,weight_decay=.01)
    lock = result/'VAL_LOCK.json'
    best = ckpt/'best.pt'
    if not lock.exists():
        rows = get('train')
        val = rows if smoke else get('val')
        anchor = evaluate(ema,val)
        ref = anchor['all']
        assert smoke or (len(rows)==579 and ref['n']==68 and abs(ref['auc']-.7152961980548187)<1e-6
                         and abs(ref['bce']-.61051779)<1e-5)
        resume = ckpt/'resume.pt'
        history,chosen,key = [],0,None
        if resume.exists():
            saved = torch.load(resume,map_location='cpu',weights_only=False)
            assert saved['identity']==stamp
            net.load_state_dict(saved['net'])
            ema.load_state_dict(saved['ema'])
            opt.load_state_dict(saved['opt'])
            history,chosen,key = saved['history'],saved['chosen'],saved['key']
            del saved
        while len(history)<(1 if smoke else 12) and len(history)-chosen<5:
            epoch = len(history)+1
            t = time.monotonic()
            entry = train(net,ema,rows,opt,epoch)
            measurement = evaluate(ema,val)
            score = measurement['all']
            pair = (score['bce'],-(score['auc'] or 0.))
            if key is None or pair<key:
                key,chosen = pair,epoch
                core.save(best,dict(model=ema.state_dict(),identity=stamp,epoch=epoch))
            entry.update(epoch=epoch,selected=chosen,val=measurement,seconds=time.monotonic()-t)
            print(epoch,chosen,pair,entry['seconds'],flush=True)
            history.append(entry)
            core.save(result/'history.json',history)
            core.save(resume,dict(identity=stamp,net=net.state_dict(),ema=ema.state_dict(),
                                  opt=opt.state_dict(),history=history,chosen=chosen,key=key))
        chosen_val = history[chosen-1]['val']
        keep = not smoke and chosen_val['all']['auc']>=ref['auc']+.01 and chosen_val['all']['bce']<=ref['bce']
        core.save(result/'val.json',dict(parent=anchor,window=chosen_val))
        bind(lock,dict(identity=stamp,epoch=chosen,keep=keep,sha=core.file_hash(best),
                       val=core.file_hash(result/'val.json')))
    choice = read(lock)
    assert choice['identity']==stamp and choice['val']==core.file_hash(result/'val.json')
    ema.load_state_dict(load(best,choice['sha'],stamp,choice['epoch']))
    if not smoke:
        core.save(result/'test.json',evaluate(ema,get('test')))
    files = ['plan','history','val','VAL_LOCK']+([] if smoke else ['test'])
    core.save(result/'DONE.json',{k:core.file_hash(result/(k+'.json')) for k in files})


if __name__=='__main__':
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument('source',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('mode',choices=['smoke','run'])
    run(cli.parse_args())
