"""C-Region and MV-Motion: separate tasks and locked sources, common case-level metrics."""
import argparse
import collections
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
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import run_full_cohort as core
from tools.run_cardiac_ce import load,bind,digest
from tools.full_cohorts import FS

CARD = 'CardiacNet'
MI = 'EchoNSTE-MI'
VIEWS = ('2CH','4CH','PLAX')
TASKS = ('PAH','ASD')


def metrics(y,z):
    from sklearn.metrics import roc_auc_score,balanced_accuracy_score,average_precision_score
    t = np.asarray(y)
    a = np.asarray(z,dtype=float)
    check = len(set(y))==2
    bce = float((np.logaddexp(0,a)-t*a).mean())
    return dict(n=len(y),positive=int(t.sum()),bce=bce,normalized=bce/.693,
                accuracy=float(((a>=0)==t).mean()),
                balanced=float(balanced_accuracy_score(t,a>=0)) if check else None,
                auc=float(roc_auc_score(t,a)) if check else None,
                average_precision=float(average_precision_score(t,a)) if check else None)


def key(score):
    return (score['auc'] if score['auc'] is not None else -1,-score['bce'])


def regional(features,logits,fit):
    # Exclude letterbox from spatial integrals, not from decoder predictions.
    y,x,h,w = fit
    mask = torch.zeros_like(logits[:,:1])
    mask[:,:,y:y+h,x:x+w] = 1
    weights = F.avg_pool2d(logits.softmax(1)[:,1:]*mask,8,8).flatten(2)
    mass = weights.sum(-1)
    area = mass*(64/(h*w))
    global_mean = features.mean(1)
    local = weights@(features-global_mean[:,None])/(1+mass[...,None])
    return global_mean,local,area


@torch.no_grad()
def cardiac_features(net,r):
    v = core.frames(r)
    state = None
    blocks = []
    for i,clip in enumerate(core.pad(v).split(16)):
        out = net['backbone'].stream_clip(clip[None].expand(-1,-1,net['backbone'].in_chans,-1,-1),state)
        state = out['final_state']
        n = min(16,len(v)-i*16)
        z = out['features'][0,:(n+1)//2].float()
        logits = net['seg'](z,14).float()
        blocks.append([t.repeat_interleave(2,0)[:n] for t in regional(z,logits,r['fit'])])
    g,l,a = [torch.cat(parts) for parts in zip(*blocks)]
    rel = a/(a.sum(1,keepdim=True)+.001)
    q = torch.quantile(a,a.new_tensor([.1,.9]),dim=0)
    return g.mean(0),l.mean(0),torch.cat([a.mean(0),a.std(0,unbiased=False),q[1]-q[0],rel.mean(0)])


class Region(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,8),nn.GELU())
        self.cls = nn.Sequential(nn.Dropout(.2),nn.Linear(48,2))
        self.direct = nn.Linear(384,2)
        with torch.no_grad():
            self.direct.weight.copy_(torch.cat([net[t].weight for t in TASKS]))
            self.direct.bias.copy_(torch.cat([net[t].bias for t in TASKS]))
        self.register_buffer('center',torch.zeros(16))
        self.register_buffer('scale',torch.ones(16))

    def forward(self,g,l,a):
        return self.direct(g)+self.cls(torch.cat([self.local(l).flatten(1),(a-self.center)/self.scale],1))


def cardiac_data(net,rows):
    samples,labels = [],[]
    for case in core.cases(CARD,rows):
        r, = case
        r['pixels'] = core.video(r)
        samples.append(cardiac_features(net,r))
        labels.append([r['cls'].get(t,-1) for t in TASKS])
    return [torch.stack(items) for items in zip(*samples)],torch.tensor(labels,device='cuda')


@torch.no_grad()
def cardiac_eval(net,head,batch):
    x,y = batch
    z = head.eval()(*x)
    result = {}
    for j,t in enumerate(TASKS):
        use = y[:,j]>=0
        truth = y[use,j].tolist()
        result[t] = dict(region=metrics(truth,z[use,j].tolist()),
                         parent=metrics(truth,net[t](x[0][use]).flatten().tolist()))
    return result


@torch.no_grad()
def acquisition_audit(base,head,batch,rows):
    # Metadata is only consulted after inference; soft area is not accuracy.
    x,y = batch
    predictions = {'parent':base['PAH'](x[0]).flatten(), 'region':head.eval()(*x)[:,0]}
    assert len(rows)==len(y) and TASKS[0]=='PAH'
    strata = {}
    for i,r in enumerate(rows):
        assert y[i,0].item()==r['cls'].get('PAH',-1)
        if y[i,0]<0:
            continue
        _,h,w = r['records'][r['key']]['thw']
        key = f"{h}x{w}:" + ('nonempty' if any(m.any() for m in r['masks'].values()) else 'empty')
        strata.setdefault(key,[]).append(i)
        if (h,w)==(600,800):
            strata.setdefault('600x800:all',[]).append(i)
    result = {}
    for key,ids in strata.items():
        truth = y[ids,0].bool()
        result[key] = dict(n=len(ids),positive=int(truth.sum()),
                           mean_soft_area=x[2][ids,:4].mean(0).tolist())
        for task,z in predictions.items():
            result[key][task] = dict(fp=int(((z[ids]>=0)&~truth).sum()),
                                     fn=int(((z[ids]<0)&truth).sum()))
            if key=='600x800:all':
                result[key][task].update(metrics(truth.long().tolist(),z[ids].tolist()))
    return result


def region_loss(out,y):
    valid = y>=0
    losses = F.binary_cross_entropy_with_logits(out,y.clamp_min(0).float(),reduction='none')
    return ((losses*valid).sum(0)/valid.sum(0).clamp_min(1)).mean()


def view_index(name):
    return VIEWS.index(name)


class Motion(nn.Module):
    def __init__(self,backbone):
        super().__init__()
        self.backbone = backbone
        self.projection = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,16))
        self.global_cls = nn.Linear(384,1)
        self.fuse = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,32),nn.GELU(),nn.Dropout(.2))
        self.views = nn.Embedding(3,32)
        self.output = nn.Linear(32,2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def step(self,clip,state):
        result = self.backbone.stream_clip(clip,state)
        z = result['features'][0].float()
        cells = z.reshape(8,2,7,2,7,384).mean((2,4))
        local = self.projection(cells-cells.mean((1,2),keepdim=True))
        return result['final_state'],z.mean(1),local.flatten(1)

    def forward(self,clips,ids):
        assert len(set(ids))==len(clips)==len(ids)>0
        rows,g = [],[]
        for x in clips:
            state = None
            chunks = []
            for clip in core.pad(x).split(16):
                inp = clip[None].expand(-1,-1,self.backbone.in_chans,-1,-1)
                if self.training:
                    state,glob,local = checkpoint(self.step,inp,state,use_reentrant=False)
                else:
                    state,glob,local = self.step(inp,state)
                chunks.append((glob,local))
            glob,local = [torch.cat(v)[:(len(x)+1)//2].float() for v in zip(*chunks)]
            g.append(glob.repeat_interleave(2,0)[:len(x)].mean(0))
            rows.append(torch.cat([local.mean(0),local.std(0,unbiased=False)]))
        h = self.fuse(torch.stack(rows))
        extra,gate = self.output(h*(1+.5*torch.tanh(self.views(torch.tensor(ids,device=h.device))))).float().unbind(1)
        logits = self.global_cls(torch.stack(g)).float().flatten()+extra
        return (gate.softmax(0)*logits).sum(),logits


def mi_data(rows,lookup):
    cases = core.cases(MI,rows)
    for case in cases:
        for r in case:
            r['pixels'] = core.video(r)
            r['id'] = lookup[r['key']]
        assert len(set(r['id'] for r in case))==len(case)
        assert len(set(r['cls']['NSTEMI'] for r in case))==1
    return cases


def inputs(case,epoch=0):
    clips = []
    for r in case:
        x = core.frames(r)
        if epoch:
            rng = random.Random(digest([42,epoch,r['key']]))
            y,x0 = [rng.choice([0,1,2,3,rng.choice([-4,4]),-3,-2,-1]) for _ in range(2)]
            x = F.pad(x,(4,4,4,4))[...,4-y:116-y,4-x0:116-x0]
        clips.append(x)
    return clips,[r['id'] for r in case]


@torch.no_grad()
def mi_eval(net,cases):
    net.eval()
    entries = collections.defaultdict(list)
    for case in cases:
        clips,ids = inputs(case)
        value,single = net(clips,ids)
        label = case[0]['cls']['NSTEMI']
        entries['all'].append((label,value.item()))
        for i,v in zip(ids,single.tolist()):
            entries[VIEWS[i]].append((label,v))
    return {name:metrics(*zip(*items)) for name,items in entries.items()}


def optimize(net,train,opt,epoch,card):
    net.train()
    torch.manual_seed(42+epoch)
    size = len(train[1]) if card else len(train)
    order = random.Random(42+epoch).sample(range(size),size)
    batch = 32 if card else 16
    total = 0.
    for i in range(0,size,batch):
        opt.zero_grad(set_to_none=True)
        ids = order[i:i+batch]
        if card:
            x,y = train
            value = region_loss(net(*(t[ids] for t in x)),y[ids])
            value.backward()
            total += len(ids)*value.item()
        else:
            t = epoch-1+i/size
            factor = min(1.,t+.05)*(.5+.5*math.cos(math.pi*max(t-1,0)/14))
            for group,lr in zip(opt.param_groups,[7e-6,3e-4]):
                group['lr'] = lr*factor
            for idx in ids:
                case = train[idx]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    combined,single = net(*inputs(case,epoch))
                    target = combined.new_tensor(float(case[0]['cls']['NSTEMI']))
                    value = .85*F.binary_cross_entropy_with_logits(combined,target)
                    value += .15*F.binary_cross_entropy_with_logits(single,target.expand_as(single))
                (value/len(ids)).backward()
                total += value.item()
        assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
        opt.step()
    return total/size


def run(args):
    name,card,smoke = args.name,args.name==CARD,args.mode=='smoke'
    root = (args.dest/'smoke' if smoke else args.dest)/name
    result,ckpt = root/'result',root/'ckpt'
    for folder in (result,ckpt):
        folder.mkdir(parents=True,exist_ok=True)
    src = args.source/name
    read = lambda path:json.loads(path.read_text())
    parent = read(src/'result/plan.json')
    lock = read(src/'result/VAL_LOCK.json')
    splits = core.cohorts(name)
    assert digest(parent)==lock['identity'] and parent['split']==core.summary(splits) and not parent['smoke']
    stage = 'ft' if card else 'ssl'
    selected = lock['finetuning' if card else 'pretraining']
    if not card:
        assert selected['epoch']==400 and selected['sha']=='322df93022dbb7a5b2c9e1d0dc016ca1e28e9e0bda633e05aee8ed25d07809b3'
    source = src/'ckpt'/(stage+'_selected.pt')
    plan = dict(name=name,smoke=smoke,parent=lock,code=core.file_hash(__file__),seed=42,
                selection='max PAH AUC then min BCE; per-task fallback' if card else 'max all-view AUC then min BCE',
                max_epochs=40 if card else 15,patience=7 if card else 5)
    bind(result/'plan.json',plan)
    if (result/'DONE.json').exists():
        return
    torch.manual_seed(42)
    core.cv2.setNumThreads(1)
    base,_,_ = core.load_final_model(core.ZERO,{},42)
    state = load(source,selected['sha'],lock['identity'],selected['epoch'])
    if card:
        base = core.heads(base.cuda(),name)
        base.load_state_dict(state)
        base.eval().requires_grad_(False)
        torch.manual_seed(42)
        net = Region(base).cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.03)
        get = lambda rows:cardiac_data(base,rows)
        evaluate = lambda batch:cardiac_eval(base,net,batch)
    else:
        base.load_state_dict(state)
        torch.manual_seed(42)
        net = Motion(base).cuda()
        opt = torch.optim.AdamW([dict(params=base.parameters()),
            dict(params=[p for k,p in net.named_parameters() if not k.startswith('backbone.')])],weight_decay=.01)
        with (FS/MI/'v1/files.csv').open(encoding='utf-8-sig') as f:
            lookup = {r['class_id_filename_group']+'_'+r['view']:view_index(r['view']) for r in csv.DictReader(f)}
        get = lambda rows:mi_data(rows,lookup)
        evaluate = lambda batch:mi_eval(net,batch)
    stamp = digest(plan)
    best_path = ckpt/'best.pt'
    if not (result/'VAL_LOCK.json').exists():
        if smoke:
            rows = splits['train']
            ids = list(dict.fromkeys(r.get('case',r['group']) for r in rows))[:12]
            train = val = get([r for r in rows if r.get('case',r['group']) in ids])
        else:
            train = get(splits['train'])
            val = get(splits['val'])
        if card:
            a = train[0][2]
            net.center.copy_(a.mean(0))
            net.scale.copy_(a.std(0,unbiased=False).clamp_min(.001))
        resume = ckpt/'resume.pt'
        best,epoch,chosen,history = None,0,0,[]
        if resume.exists():
            saved = torch.load(resume,map_location='cpu',weights_only=False)
            assert saved['identity']==stamp
            net.load_state_dict(saved['model'])
            opt.load_state_dict(saved['optimizer'])
            best,epoch,chosen,history = [saved[k] for k in ('best','epoch','chosen','history')]
        while epoch<(1 if smoke else plan['max_epochs']) and epoch-chosen<plan['patience']:
            epoch += 1
            t = time.monotonic()
            loss = optimize(net,train,opt,epoch,card)
            score = evaluate(val)
            rank = key(score['PAH']['region'] if card else score['all'])
            if best is None or rank>best:
                best,chosen = rank,epoch
                core.save(best_path,dict(identity=stamp,epoch=epoch,model=net.state_dict()))
            history.append(dict(epoch=epoch,loss=loss,metrics=score,selected=chosen,seconds=time.monotonic()-t))
            print(history[-1],flush=True)
            core.save(resume,dict(identity=stamp,epoch=epoch,model=net.state_dict(),optimizer=opt.state_dict(),
                                  history=history,best=best,chosen=chosen))
        entry = history[chosen-1]['metrics']
        keep = {task:key(v['region'])>key(v['parent']) for task,v in entry.items()} if card else {}
        core.save(result/'history.json',history)
        core.save(result/'val.json',entry)
        bind(result/'VAL_LOCK.json',dict(identity=stamp,epoch=chosen,keep=keep,
             sha=core.file_hash(best_path),val=core.file_hash(result/'val.json')))
        if card and not smoke:
            net.load_state_dict(load(best_path,core.file_hash(best_path),stamp,chosen))
            for split,batch in [('train',train),('val',val)]:
                print('PAH audit',split,json.dumps(acquisition_audit(base,net,batch,splits[split])),flush=True)
        del train,val
    decision = read(result/'VAL_LOCK.json')
    assert decision['val']==core.file_hash(result/'val.json') and decision['identity']==stamp
    net.load_state_dict(load(best_path,decision['sha'],stamp,decision['epoch']))
    if not smoke:
        core.save(result/'test.json',evaluate(get(splits['test'])))
    files = ['plan','history','val','VAL_LOCK']+([] if smoke else ['test'])
    core.save(result/'DONE.json',{k:core.file_hash(result/(k+'.json')) for k in files})


if __name__=='__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument('name',choices=(CARD,MI))
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('mode',choices=('smoke','run'))
    run(p.parse_args())
