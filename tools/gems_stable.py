"""One low-LR continuation of the extended GEMS cohort, EMA only for evaluation."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import full_cohorts as data,run_full_cohort as core
from tools.run_cardiac_ce import bind,digest,load

NAME = 'GEMS_LV'
PARENT = '25858cf2ae0c78630eeeb0837a8665c3317c6f43e626975cd662783152ea544c'


def eligible(val):
    e,d = val['ema'],val['parent']
    gain = d['ef_mae_pp']['mean']-e['ef_mae_pp']['mean']
    dice = e['dice']['mean']-d['dice']['mean']
    return (gain>=.20 and dice>=-.001) or (dice>=.0015 and gain>=-.20)


def stable_source(root,prior,unified=None,*,train_check=False):
    read = lambda k:json.loads((root/'result'/(k+'.json')).read_text())
    lock,plan = read('VAL_LOCK'),read('plan')
    assert plan['smoke']==train_check and plan['parent']==prior
    if train_check:
        assert unified and plan['contrast']['arm']=='G-Contrast'
    if unified:
        from tools.unified_cr import check
        assert prior==check(unified,unified/'base'/NAME)
    else:
        assert prior['finetuning']['sha']==PARENT and eligible(read('val'))
    assert digest(plan)==lock['identity']
    assert core.file_hash(root/'result/val.json')==lock['val']
    return dict(identity=lock['identity'],finetuning=lock,original=prior),root/'ckpt/best.pt'


def batches(rows,epoch):
    ordered = random.Random(42+epoch).sample(rows,len(rows))
    n = math.ceil(len(rows)/16)
    k,extra = divmod(len(rows),n)
    start = 0
    for i in range(n):
        end = start+k+int(i<extra)
        yield ordered[start:end]
        start = end


@torch.no_grad()
def update(ema,model):
    for a,b in zip(ema.parameters(),model.parameters(),strict=True):
        if b.requires_grad:
            a.lerp_(b,1-2**(-1/13))
    for a,b in zip(ema.buffers(),model.buffers(),strict=True):
        a.copy_(b)


def rate(step,total):
    return 1e-6 + 4.5e-6*(1+math.cos(math.pi*step/(total-1)))


def epoch_step(model,ema,train,opt,epoch,ef_aux=None):
    model.train()
    torch.manual_seed(42+50+epoch)
    groups = list(batches(train,epoch+50))
    total,count = 0.,0
    for i,group in enumerate(groups):
        lr = rate((epoch-1)*len(groups)+i,30*len(groups))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        for case in group:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = core.example(model,case,50+epoch,None,ef_aux=ef_aux)
            if loss is None:
                raise ValueError('Unsupervised case in joint continuation')
            (loss/len(group)).backward()
            total += loss.item()
            count += 1
        assert torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)>0
        opt.step()
        update(ema,model)
    assert count==len(train)
    return dict(train=total/count,n=count,lr=lr,updates=len(groups))


def run(args):
    smoke = args.mode=='smoke'
    root = args.dest/'smoke' if smoke else args.dest
    result,ckpt = root/'result',root/'ckpt'
    for folder in (result,ckpt):
        folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42)
    core.cv2.setNumThreads(1)
    data.PRIVATE = args.private/'cache/GEMS_LV'
    source = args.source/NAME
    read = lambda p:json.loads(p.read_text())
    plan = read(source/'result/plan.json')
    parent = read(source/'result/VAL_LOCK.json')
    assert parent['identity']==digest(plan)
    selected = parent['finetuning']
    if getattr(args,'unified',None):
        from tools.unified_cr import check
        assert parent==check(args.unified,source)
    else:
        assert selected['sha']==PARENT and selected['epoch']==49
    splits = data.cohorts(NAME)
    assert plan['split']['cache_sha256']==core.file_hash(data.PRIVATE/'DONE.json')
    assert all(plan['split'][k]==v for k,v in data.summary(splits).items())
    protocol = dict(parent=parent,code=[core.file_hash(p) for p in (__file__,core.__file__,data.__file__)],
                    smoke=smoke,seed=42,data_start=51,ema_half_life=13,patience=9,epochs=30,
                    selection='minimum unchanged VAL joint loss, EMA only')
    contrast = getattr(args,'contrast',None)
    if contrast is not None:
        assert args.unified
        protocol['contrast'] = contrast.protocol
    bind(result/'plan.json',protocol)
    if (result/'DONE.json').exists():
        return
    identity = digest(protocol)
    net,_,_ = core.load_final_model(core.ZERO,{},42)
    model = core.heads(net.cuda(),NAME)
    model.load_state_dict(load(source/'ckpt/ft_selected.pt',selected['sha'],parent['identity'],selected['epoch']))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.01)

    def get(split):
        cases = core.cases(NAME,splits[split])
        if smoke:
            cases = cases[:4]
        for case in cases:
            for r in case:
                r['pixels'] = core.video(r)
        return cases

    lock = result/'VAL_LOCK.json'
    best = ckpt/'best.pt'
    if not lock.exists():
        train = get('train')
        assert smoke or len(train)==162
        val = train if smoke else get('val')
        if not smoke:
            anchor = core.evaluate(ema,val)
            prior = read(source/('result/ft_%04d.json'%selected['epoch']))['val']
            for k in ('dice','ef_mae_pp','joint_loss'):
                assert abs(anchor[k]['mean']-prior[k]['mean'])<1e-5
        else:
            anchor = core.evaluate(ema,train)
        resume = ckpt/'resume.pt'
        chosen,best_value,history = 0,math.inf,[]
        if resume.exists():
            saved = torch.load(resume,map_location='cpu',weights_only=False)
            assert saved['identity']==identity
            model.load_state_dict(saved['model'])
            ema.load_state_dict(saved['ema'])
            opt.load_state_dict(saved['opt'])
            chosen,best_value,history = (saved[k] for k in ('chosen','best','history'))
            del saved
        while len(history)<(1 if smoke else 30) and len(history)-chosen<9:
            epoch = len(history)+1
            start = time.monotonic()
            entry = epoch_step(model,ema,train,opt,epoch,contrast)
            measurement = core.evaluate(ema,val)
            score = measurement['joint_loss']['mean']
            if score<best_value:
                best_value,chosen = score,epoch
                core.save(best,dict(model=ema.state_dict(),identity=identity,epoch=epoch))
            entry.update(epoch=epoch,val=measurement,selected=chosen,seconds=time.monotonic()-start)
            history.append(entry)
            print(entry,flush=True)
            core.save(result/'history.json',history)
            core.save(resume,dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                                  identity=identity,chosen=chosen,best=best_value,history=history))
        core.save(result/'val.json',dict(parent=anchor,ema=history[chosen-1]['val']))
        bind(lock,dict(identity=identity,epoch=chosen,sha=core.file_hash(best),val=core.file_hash(result/'val.json')))
    choice = read(lock)
    assert choice['identity']==identity and choice['val']==core.file_hash(result/'val.json')
    ema.load_state_dict(load(best,choice['sha'],identity,choice['epoch']))
    if not smoke:
        core.save(result/'test.json',core.evaluate(ema,get('test')))
    files = ['plan','history','val','VAL_LOCK']+([] if smoke else ['test'])
    if contrast is not None and not smoke:
        core.save(result/'panel.json',contrast.panel(ema,splits['train']))
        files.append('panel')
    core.save(result/'DONE.json',{k:core.file_hash(result/(k+'.json')) for k in files})


if __name__=='__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument('--unified',type=Path)
    for name in ('source','private','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('mode',choices=['smoke','run'])
    run(p.parse_args())
