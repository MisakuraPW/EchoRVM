"""Train only a four-class frame exit. Never feed corrected logits to biplane EF."""
import argparse
import copy
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from research_pipeline import camus_transfer as ct, camus_transfer_metrics as metrics, frame_scale as fs
from research_pipeline.artifacts import digest,file_hash,mark_done,verify_done,write_json,run_lock,export_results
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_camus_transfer as v
from tools.run_ar_jg import signature
from tools.run_patch8_stage_a import lock_selection,read
from utils.checkpoint import atomic_torch_save

V = 'camus_t6_contrast_20261221'
BASE = v.OUT/'result'/V
SHA = '542d751a9877b015a337808a22520f73c98ca3b3a71b9982ce860f9cde0b2935'
MICRO = 16


def parent(device):
    seal = read(BASE/'DONE.json')
    assert file_hash(BASE/'DONE.json')=='a42ce30686392d54d66c0906b2b6a38126f96f94d2a4aad37e2b94bdb7974c7c'
    assert all(file_hash(BASE/name)==seal[name] for name in ('VAL_LOCK.json','protocol.json','runtime.json'))
    cfg = read(BASE/'protocol.json')
    assert file_hash(v.SOURCE)==cfg['source_sha256']==v.T6_HASH and read(BASE/'runtime.json')['micro']==MICRO
    net = ct.from_protocol(v.SOURCE,device,cfg)
    lock = v.restore(net,v.OUT/'ckpt'/V,BASE,cfg)
    assert lock['sha256']==SHA and lock['epoch']==47
    return net.eval().requires_grad_(False)


def load_exit(path,sha,device):
    assert file_hash(path)==sha
    state = torch.load(path,map_location='cpu',weights_only=True)
    assert state['source']==SHA
    layer = fs.CamusScale()
    layer.load_state_dict(state['model'])
    return layer.to(device).eval().requires_grad_(False)


def dataset(split,smoke,lock=None):
    if split=='testing' and (smoke or lock is None):
        raise ValueError('Only locked formal test')
    limit = (16 if split=='training' else 4) if smoke else None
    paths = v.prepare(v.DATA,v.OUT/'cache/v1',split,limit=limit,detail=True,lock=lock)
    assert len(paths)==2*(limit or (400 if split=='training' else 50))
    return ct.Cines(paths,'cuda','native')


@torch.no_grad()
def apply(layer,data,old):
    gray = data.frames2x.flatten(0,1).float()
    return torch.cat([layer(x,z) for x,z in zip(gray.split(32),old.flatten(0,1).split(32),
                                                strict=True)]).view_as(old)


def native_score(outputs,truth):
    rows = []
    for logits,gt in zip(outputs.cpu(),truth,strict=True):
        pred = metrics.native_masks(logits,gt.shape[-2:],2)
        rows.extend(metrics.measures(a,b) for a,b in zip(pred,gt,strict=True))
    return metrics.summarize(rows)['macro']['dice_pct']


def update(layer,opt,train,old,ids,flip,micro):
    opt.zero_grad(set_to_none=True)
    total = 0.
    for ix in ids.split(micro):
        # Each ID is one patient with both endpoints in both views.
        views = (2*ix[:,None]+torch.arange(2,device=ix.device)).flatten()
        gray,logits,y = (x[views].flatten(0,1) for x in (train.frames2x,old,train.targets2x))
        mirror = flip[ix].repeat_interleave(4)[:,None,None]
        def aug(x,m):
            return torch.where(m,x.flip(-1),x)
        loss = layer.loss(aug(gray.float(),mirror),aug(logits,mirror[:,None]),aug(y,mirror))*len(ix)/len(ids)
        loss.backward()
        total = total+loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return total,norm


def optimizer(layer):
    return torch.optim.AdamW(layer.parameters(),lr=.0003,weight_decay=.01)


def fit(layer,train,old,val,dev,dest,ckpt,protocol):
    truth = []
    for p in val.paths:
        with np.load(p,allow_pickle=False) as item:
            truth.append(item['native'])
    assert torch.equal(apply(layer,val,dev),dev)
    n = len(train.paths)//2
    opt = optimizer(layer)
    last = ckpt/'last.pt'
    if last.exists():
        saved = torch.load(last,map_location='cpu',weights_only=False)
        assert saved['protocol']==protocol
        layer.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        hist,best,trials = saved['hist'],saved['best'],saved['trials']
    else:
        hist,best,trials = [],None,[]
        for micro in (2,4,8):
            replica = copy.deepcopy(layer)
            tmp = optimizer(replica)
            torch.cuda.reset_peak_memory_stats()
            for i in range(4):
                if i==1:
                    torch.cuda.synchronize()
                    start = time.monotonic()
                update(replica,tmp,train,old,torch.arange(8,device='cuda'),
                       torch.zeros(n,device='cuda',dtype=torch.bool),micro)
            torch.cuda.synchronize()
            assert all(p.grad is not None and p.grad.norm()>0 for p in replica.parameters())
            trials.append(dict(micro=micro,patients_s=24/(time.monotonic()-start),peak=torch.cuda.max_memory_allocated()))
    micro = max(trials,key=lambda r:r['patients_s'])['micro']
    write_json(dest/'runtime.json',dict(micro=micro,trials=trials))
    for epoch in range(len(hist)+1,2 if protocol['smoke'] else 25):
        if best and len(hist)-best['epoch']>=6:
            break
        start = time.monotonic()
        rng = torch.Generator().manual_seed(20261221+epoch)
        order = torch.randperm(n,generator=rng).cuda()
        flip = (torch.rand(n,generator=rng)<.5).cuda()
        total = 0.
        layer.train()
        for ids in order.split(8):
            loss,norm = update(layer,opt,train,old,ids,flip,micro)
            total = total+loss*len(ids)
        score = native_score(apply(layer.eval(),val,dev),truth)
        hist.append(dict(epoch=epoch,dice=score,loss=float(total/n),seconds=time.monotonic()-start,grad=float(norm)))
        print(hist[-1],flush=True)
        if best is None or score>best['dice']:
            best = dict(epoch=epoch,dice=score,model=copy.deepcopy(layer.state_dict()))
        atomic_torch_save(dict(protocol=protocol,model=layer.state_dict(),opt=opt.state_dict(),trials=trials,
                               hist=hist,best=best),last)
    csv_rows(dest/'history.csv',hist)
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(8,3),layout='constrained')
    for ax,key in zip(axes,('loss','dice')):
        ax.plot([r['epoch'] for r in hist],[r[key] for r in hist])
        ax.set(xlabel='Epoch',ylabel=key)
    fig.savefig(dest/'training.png',dpi=160)
    plt.close(fig)
    path = ckpt/'best.pt'
    if not path.exists():
        atomic_torch_save(dict(source=SHA,**best),path)
    saved = torch.load(path,map_location='cpu',weights_only=True)
    assert saved['epoch']==best['epoch'] and all(torch.equal(t.cpu(),saved['model'][k]) for k,t in best['model'].items())
    return dict(epoch=best['epoch'],dice=best['dice'],sha256=file_hash(path),
                split='validation',smoke=protocol['smoke'],source=SHA,protocol=digest(protocol))


@torch.no_grad()
def report(net,layer,data,cache,split,smoke):
    ef,old = cache
    original = metrics.evaluate(net,data,MICRO,native=True,frozen=cache)
    if not smoke:
        ref = read(BASE/(split+'.json'))
        assert file_hash(BASE/(split+'.json'))==read(BASE/'DONE.json')[split+'.json']
        for k in ('2CH','4CH','mean_views','joint_biplane'):
            assert abs(ref['ef_pp'][k]['mae']-original['ef_pp'][k]['mae'])<1e-5,k
        assert ref['native']['all']['macro']['dice_pct']==original['native']['all']['macro']['dice_pct']
    def outputs():
        return ef.reshape(-1,2).clone(),ct.paired_shape(net,old.flatten(0,1))
    direct,geometry = outputs()
    corrected = apply(layer,data,old)
    result = metrics.evaluate(net,data,MICRO,native=True,frozen=cache,corrected=corrected)
    after,paired = outputs()
    assert torch.equal(direct,after) and torch.equal(geometry,paired)
    assert torch.equal((direct.mean(1)+geometry)/2,(after.mean(1)+paired)/2)
    assert result['ef_pp']==original['ef_pp']
    gains = {k:result['native']['all'][k]['dice_pct']-original['native']['all'][k]['dice_pct']
             for k in ('macro','LV','MYO','LA')}
    result.update(V=original['native'],gains=gains,identical_direct=len(ef),identical_fused=len(ef)//2,
                  geometry_source='Original V four-class logits before frame exit')
    print(split,gains,flush=True)
    return result


def run(args):
    smoke = args.action=='smoke'
    torch.manual_seed(20261221)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    net = parent('cpu' if args.action=='plan' else 'cuda')
    if args.action=='plan':
        print('V verified',SHA)
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = v.OUT/'result'/tag,v.OUT/'ckpt'/tag
    with run_lock(dest):
        if not verify_done(dest):
            ckpt.mkdir(parents=True,exist_ok=True)
            train,val = dataset('training',smoke),dataset('validation',smoke)
            dev = digest(train.stamps+val.stamps)
            assert smoke or dev==read(BASE/'protocol.json')['dev']
            layer = fs.CamusScale().cuda()
            protocol = dict(source=SHA,dev=dev,seed=20261221,smoke=smoke,frozen=signature(net),
                code=[file_hash(p) for p in (__file__,fs.__file__,ct.__file__,metrics.__file__)],
                parameters=sum(p.numel() for p in layer.parameters()),selection='max native VAL macro Dice, earliest',
                training='24 epochs patience 6; AdamW .0003; 8 patients; synchronized horizontal flip',
                gate='macro >=+.10 pp and each class >=-.05 pp')
            lock_selection(dest/'protocol.json',protocol)
            lock = dest/'VAL_LOCK.json'
            if not lock.exists():
                dev_cache = metrics.frozen_predictions(net,val,MICRO)
                old = metrics.frozen_predictions(net,train,MICRO)[1]
                best = fit(layer,train,old,val,dev_cache[1],dest,ckpt,protocol)
                layer = load_exit(ckpt/'best.pt',best['sha256'],'cuda')
                result = report(net,layer,val,dev_cache,'validation',smoke)
                assert abs(result['native']['all']['macro']['dice_pct']-best['dice'])<1e-6
                g = result['gains']
                best['candidate'] = g['macro']>=.1 and min(g.values())>=-.05
                write_json(dest/'validation.json',result)
                lock_selection(lock,dict(best,val=file_hash(dest/'validation.json')))
            files = ['protocol.json','runtime.json','history.csv','training.png','VAL_LOCK.json','validation.json']
            selected = read(lock)
            assert selected['val']==file_hash(dest/'validation.json') and selected['protocol']==digest(protocol)
            if not smoke:
                layer = load_exit(ckpt/'best.pt',selected['sha256'],'cuda')
                test = dataset('testing',False,lock)
                cache = metrics.frozen_predictions(net,test,MICRO)
                write_json(dest/'testing.json',report(net,layer,test,cache,'testing',False))
                files.append('testing.json')
            assert signature(net)==protocol['frozen']
            mark_done(dest,files)
        if not smoke:
            print(export_results(dest,v.OUT/'exports'/(tag+'.zip')))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['plan','smoke','run'])
    cli.add_argument('--tag',required=True,type=safe_name)
    run(cli.parse_args())
