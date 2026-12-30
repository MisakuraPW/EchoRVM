"""Single-corpus A-R400 replication with task-masked joint full fine tuning."""
import collections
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
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.full_cohorts import cohorts, summary, labels, video, SETS
from tools.run_full_dynamic import ZERO, SHA, file_hash
from models.final_temporal_mae import load_final_model
from models.downstream import ViTPatchSegDecoder
from models.ef_readout import TemporalEFReadout
from models.video_mae import tubelet_patchify
from research_pipeline.mae_execution import active_clip_loss
from research_pipeline.readout_calibration import transfer_seg_decoder
from research_pipeline.ar_je import Online

CLASSES = dict(CAMUS=4,TED=3,CardiacNet=5,GEMS_LV=2)
DIAG = {'CardiacNet':['ASD','PAH'],'EchoNSTE-MI':['NSTEMI']}


def save(path,value):
    tmp = path.with_suffix('.tmp')
    if path.suffix=='.pt':
        torch.save(value,tmp)
    else:
        tmp.write_text(json.dumps(value,sort_keys=True,allow_nan=False))
    os.replace(tmp,path)


def frames(r,start=0,n=None):
    a = r['pixels'][start:None if n is None else start+n]
    x = torch.tensor(np.asarray(a),device='cuda',dtype=torch.float32).unsqueeze(1)
    return x/255 if a.dtype==np.uint8 else x


def pad(x):
    return torch.cat([x,x[-1:].expand((-len(x))%16,-1,-1,-1)])


def short_loss(net,x,seed,record_ids=None):
    # Repeat-last only for model shape. Remove invalid pixels even in odd tubelets.
    b = len(x)
    v = torch.stack([pad(a) for a in x]).expand(-1,-1,net.in_chans,-1,-1)
    if record_ids is None:
        order = torch.rand(b,196,device=v.device,generator=torch.Generator(device=v.device).manual_seed(seed)).argsort(1)
    else:
        assert len(record_ids)==b
        order = torch.stack([torch.rand(196,device=v.device,generator=torch.Generator(
            device=v.device).manual_seed(seed+i*1009)) for i in record_ids]).argsort(1)
    mask = net.reconstruction_mask(b,v.device,0,order)
    encoded,_ = net.encode_current(v,mask,None)
    pred = net._decode(encoded,mask,None).float()
    target = tubelet_patchify(net._normalize_input(v),2,8).float()
    steps = torch.arange(16,device=v.device).reshape(1,8,1,2,1)
    valid = steps<torch.tensor(list(map(len,x)),device=v.device)[:,None,None,None,None]
    keep = valid.expand(b,8,196,2,target.size(-1)//2).reshape_as(target)
    count = keep.sum(-1,keepdim=True).clamp_min(1)
    if net.norm_pix_loss:
        centered = target-(target*keep).sum(-1,keepdim=True)/count
        target = centered/((centered.square()*keep).sum(-1,keepdim=True)/count+1e-6).sqrt()
    w = keep & mask.unsqueeze(-1)
    return (((pred-target).square()*w).sum((1,2))/w.sum((1,2))).mean()


def ssl_loss(net,batch,epoch):
    long,short = [],[]
    for i,r in batch:
        n = len(r['pixels'])
        k = min(64,16*(n//16))
        if k:
            t = random.Random(42+epoch*100003+i).randrange(n-k+1)
            long.append(dict(video=frames(r,t,k),record_index=i))
        else:
            short.append(frames(r))
    seed = epoch*100003+42
    loss = active_clip_loss(net,long,seed)*len(long) if long else 0
    if short:
        loss = loss+short_loss(net,short,seed+batch[0][0])*len(short)
    return loss/len(batch)


def cases(name,rr):
    out = collections.defaultdict(list)
    for r in labels(name,rr):
        out[r.get('case',r['group'])].append(r)
    return list(out.values())


def heads(net,name):
    parts = nn.ModuleDict({'backbone':net})
    if name in CLASSES:
        seg = ViTPatchSegDecoder(384,CLASSES[name],14)
        transfer_seg_decoder(net,seg)
        parts['seg'] = seg
    if name not in DIAG:
        ef = TemporalEFReadout(384)
        nn.init.zeros_(ef.regress[-1].weight)
        nn.init.constant_(ef.regress[-1].bias,.556)
        parts['ef'] = ef
    for key in DIAG.get(name,[]):
        parts[key] = nn.Linear(384,1)
    return parts.cuda()


def trajectory(model,r,epoch):
    x = frames(r)
    n = len(x)
    items = list(r['masks'].items())
    times = [i if isinstance(i,int) else i[0] for i,_ in items]
    assert all(0<=i<n for i in times)
    y = torch.tensor(np.stack([m for _,m in items]),device=x.device) if items else None
    if epoch:
        seed = hashlib.sha256(f"42:{epoch}:{r['key']}".encode()).digest()
        rng = random.Random(seed)
        dy,dx = [rng.choice([0,1,2,3,rng.choice([-4,4]),-3,-2,-1]) for _ in range(2)]
        def shift(t):
            return F.pad(t,(4,4,4,4))[...,4-dy:116-dy,4-dx:116-dx]
        if y is None or (shift(y).sum()==y.sum()).item():
            x = shift(x)
            if y is not None:
                y = shift(y)
    backbone = model['backbone']
    x = pad(x).expand(-1,backbone.in_chans,-1,-1)
    desc,planes,reads = [],{},[]
    online = Online(model['ef'],'all') if 'ef' in model else None
    state = None
    def step(clip,previous):
        out = backbone.stream_clip(clip,previous)
        return out['final_state'],out['frame_outputs'].mean(2),out['features']
    for start in range(0,n,16):
        clip = x[None,start:start+16]
        if epoch:
            state,d,z = checkpoint(step,clip,state,use_reentrant=False)
        else:
            state,d,z = step(clip,state)
        desc.append(d[:,:min(16,n-start)])
        if online and start+16<=n:
            pred = online.push(d)
            if pred is not None:
                reads.append(pred.squeeze())
        for j,t in enumerate(times):
            if start<=t<start+16:
                planes[j] = z[0,(t-start)//2]
    tokens = torch.cat(desc,1).float()
    if online and not reads:
        reads.append(model['ef'](tokens).squeeze()*100)
    ef = torch.stack(reads).mean() if reads else None
    logits = model['seg'](torch.stack([planes[j] for j in range(len(items))]),14).float() if items else None
    return tokens.mean(1),ef,logits,y


def supervised_seg_loss(logits, labels, dice, valid, cardiac_ce=False):
    if not valid.any():
        return None
    loss = 1-dice[valid].mean()
    if cardiac_ce:
        assert logits.shape[1]==5
        annotated = valid.any(1)
        loss = loss + .3*F.cross_entropy(logits[annotated],labels[annotated].long())
    return loss


def example(model,case,epoch,stats,cardiac_ce=False,*,pah_weight=None,ef_aux=None):
    ef,diag = collections.defaultdict(list),collections.defaultdict(list)
    if ef_aux is not None:
        assert epoch>0 and stats is None
        by_cine = collections.defaultdict(dict)
    losses,seg,hard = [],[],[]
    for r in case:
        z,e,p,y = trajectory(model,r,epoch)
        for key,val in r['ef']:
            ef[key].append((e,val))
            if ef_aux is not None:
                assert r['key'] not in by_cine[key]
                by_cine[key][r['key']] = e
        for key,val in r['cls'].items():
            diag[key].append((model[key](z).float().squeeze(),val))
        if p is None:
            continue
        target = F.one_hot(y.long(),p.size(1)).movedim(-1,1).float()[:,1:]
        prob = p.softmax(1)[:,1:]
        total = target.sum((2,3))
        valid = total>0
        dice = (2*(prob*target).sum((2,3))+1e-5)/(prob.sum((2,3))+total+1e-5)
        loss = supervised_seg_loss(p,y,dice,valid,cardiac_ce)
        if loss is not None:
            seg.append(loss)
        if stats is not None:
            pred = F.one_hot(p.argmax(1),p.size(1)).movedim(-1,1).float()[:,1:]
            hd = 2*(pred*target).sum((2,3))/(pred.sum((2,3))+total).clamp_min(1)
            for k in range(hd.size(1)):
                stats['id'+str(k+1)].extend(hd[:,k][valid[:,k]].tolist())
            hard.extend(hd[valid].tolist())
            stats['annotated_frames'].append(len(y))
    if seg:
        losses.append(torch.stack(seg).mean()/.08)
    if hard:
        stats['dice'].append(float(np.mean(hard)))
    if ef:
        errors = []
        for cycle,views in ef.items():
            pred = torch.stack([a for a,_ in views]).mean()
            target = float(np.mean([b for _,b in views]))
            assert 0<=target<=100
            err = (pred-target).abs()
            if ef_aux is not None:
                err = ef_aux(err,cycle,by_cine[cycle])
            errors.append(err)
        mae = torch.stack(errors).mean()
        losses.append(mae/4)
        if stats is not None:
            stats['ef_mae_pp'].append(mae.item())
    pah_index = None
    for key,views in diag.items():
        assert len(set(b for _,b in views))==1
        a = torch.stack([a for a,_ in views]).mean()
        b = views[0][1]
        if key=='PAH':
            pah_index = len(losses)
        losses.append(F.binary_cross_entropy_with_logits(a,a.new_tensor(float(b)))/.693)
        if stats is not None:
            stats[key].append((b,a.item()))
    if pah_weight is not None and pah_index is not None:
        assert epoch>0 and cardiac_ce and stats is None and 0<pah_weight<=1
        # The outer mean retains 1/k for every other available task.
        losses[pah_index] = losses[pah_index]*(pah_weight*len(losses))
    return torch.stack(losses).mean() if losses else None


@torch.no_grad()
def evaluate(model,data):
    model.eval()
    stats = collections.defaultdict(list)
    for group in data:
        loss = example(model,group,0,stats)
        if loss is not None:
            stats['joint_loss'].append(loss.item())
    result = {}
    for k,x in stats.items():
        if not x:
            continue
        if k in ('ASD','PAH','NSTEMI'):
            from sklearn.metrics import roc_auc_score
            y,a = np.array(x).T
            result[k] = dict(n=len(x),positive=int(y.sum()),accuracy=float(np.mean((a>=0)==y)),
                             auc=float(roc_auc_score(y,a)) if len(set(y))==2 else None)
        else:
            result[k] = dict(n=len(x),mean=float(np.mean(x)),total=float(sum(x)))
    return result


def train(model,data,val,root,smoke,identity,*,cardiac_ce=False,pah_weight=None,on_val=None,anchor=None):
    ssl = val is None
    stage = 'ssl' if ssl else 'ft'
    epochs = 1 if smoke else (400 if ssl else 50)
    batch = 64 if ssl else 16
    opt = torch.optim.AdamW(model.parameters(),lr=1e-4 if ssl else 3e-5,
                            betas=(.9,.95 if ssl else .999),weight_decay=.05 if ssl else .01)
    path = root/'ckpt'/(stage+'_resume.pt')
    best = root/'ckpt'/(stage+'_selected.pt')
    start,score,chosen = 0,math.inf,0
    if path.exists():
        old = torch.load(path,map_location='cpu',weights_only=False)
        assert old['identity']==identity
        model.load_state_dict(old['model'])
        opt.load_state_dict(old['optimizer'])
        start,score,chosen = old['epoch'],old['score'],old['chosen']
        if anchor is not None:
            anchor.restore(old['anchor'],start)
        del old
    rows = list(enumerate(data)) if ssl else data
    for epoch in range(start+1,epochs+1):
        if not ssl and epoch-chosen>10:
            break
        begin = time.monotonic()
        model.train()
        torch.manual_seed(42+epoch)
        order = random.Random(42+epoch).sample(rows,len(rows))
        total,count = 0.,0
        for j in range(0,len(rows),batch):
            group = order[j:j+batch]
            opt.zero_grad(set_to_none=True)
            if ssl:
                t = epoch-1+j/len(rows)
                mult = (t+1)/40 if t<40 else .5*(1+math.cos(math.pi*(t-40)/360))
                opt.param_groups[0]['lr'] = 1e-4*min(1.,mult)
            micro = 16 if ssl else 1
            for i in range(0,len(group),micro):
                block = group[i:i+micro]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss = ssl_loss(model,block,epoch) if ssl else example(
                        model,block[0],epoch,None,cardiac_ce,pah_weight=pah_weight)
                if loss is None:
                    continue
                (loss*len(block)/len(group)).backward()
                total += loss.detach().item()*len(block)
                count += len(block)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if norm>0:
                opt.step()
                if anchor is not None:
                    anchor.pull()
            if j==0:
                print(stage,epoch,'first update',float(norm),'peak',torch.cuda.max_memory_allocated())
                assert norm>0
        assert count>0
        report = dict(epoch=epoch,train=total/count,n=count,lr=opt.param_groups[0]['lr'])
        if anchor is not None:
            report['anchor'] = anchor.report(epoch)
        if ssl:
            chosen,score = epoch,report['train']
        else:
            report['val'] = evaluate(model,val)
            metric = report['val']['joint_loss']['mean']
            if metric<score:
                chosen,score = epoch,metric
        report.update(selected=chosen,seconds=time.monotonic()-begin)
        print(report)
        state = dict(model=model.state_dict(),epoch=epoch,identity=identity,chosen=chosen,score=score)
        if chosen==epoch and (not ssl or epoch==epochs):
            save(best,state)
        if on_val is not None:
            assert not ssl and not smoke
            on_val(root,state,report)
        save(root/'result'/f'{stage}_{epoch:04d}.json',report)
        # Bound file-disk traffic on small cohorts; restart at most four SSL epochs back.
        if not ssl or epoch%5==0 or epoch==epochs:
            resume = dict(state,optimizer=opt.state_dict())
            if anchor is not None:
                resume['anchor'] = report['anchor']
            save(path,resume)
    state = torch.load(best,map_location='cpu',weights_only=False)
    assert state['epoch']==chosen and state['identity']==identity
    model.load_state_dict(state['model'])
    return dict(epoch=chosen,sha=file_hash(best),score=score)


def run(name,root,smoke):
    assert name in SETS and file_hash(ZERO)==SHA
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    for folder in ['result','ckpt']:
        (root/folder).mkdir(exist_ok=True,parents=True)
    result = root/'result'
    if (result/'DONE.json').exists():
        return
    splits = cohorts(name)
    plan = dict(name=name,split=summary(splits),zero=SHA,smoke=smoke,ssl='all splits unlabelled',
                select='min VAL per-case mean of available softDice loss/.08, EF MAE/4, BCE/.693')
    identity = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    save(result/'plan.json',plan)
    rows = sum(splits.values(),[])
    if smoke:
        trainrows = splits['train']
        keys = list(dict.fromkeys(r.get('case',r['group']) for r in trainrows))[:2]
        rows = [r for r in trainrows if r.get('case',r['group']) in keys]
    for i,r in enumerate(rows):
        r['pixels'] = video(r)
        if not len(r['pixels']):
            raise ValueError('Empty cine')
        if i%200==0:
            print('images',i,len(rows))
    net,_,meta = load_final_model(ZERO,{},42)
    assert meta['source_epoch']==0
    net.cuda()
    if smoke and name=='CAMUS':
        short_loss(net,[frames(rows[0])[:9]],42).backward()
        net.zero_grad(set_to_none=True)
    ssl = train(net,rows,None,root,smoke,identity)
    torch.manual_seed(42)
    model = heads(net,name)
    trainset = cases(name,rows if smoke else splits['train'])
    val = trainset if smoke else cases(name,splits['val'])
    lock = train(model,trainset,val,root,smoke,identity)
    evidence = dict(identity=identity,pretraining=ssl,finetuning=lock)
    if not smoke:
        save(result/'VAL_LOCK.json',evidence)
        assert json.loads((result/'VAL_LOCK.json').read_text())==evidence
        evidence['TEST'] = evaluate(model,cases(name,splits['test']))
        print('TEST aggregate',evidence['TEST'])
    save(result/'DONE.json',evidence)


if __name__=='__main__':
    if sys.argv[3] not in ('smoke','run'):
        raise SystemExit('Expected smoke or run')
    run(sys.argv[1],Path(sys.argv[2]),sys.argv[3]=='smoke')
