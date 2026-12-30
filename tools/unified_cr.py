"""One public TRAIN-only A-R400 pretraining, independent downstream branches."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import full_cohorts as data,run_full_cohort as core
from tools.run_cardiac_ce import bind,digest,load
from research_pipeline.mae_execution import active_clip_loss

DYN = Path('/root/autodl-fs/outputs_cr_spatial/manifests/dynamic_w64_h0_ssl.json')
PUBLIC = {'dynamic':7465,'CAMUS':800,'CardiacNet':376,'EchoNSTE-MI':1734}
GEMS = 'ffe3826592fb5970386f5f0e82b71777f33b3a6c6e97fcb76712f2faa23f5786'
read = lambda p:json.loads(p.read_text())


def public():
    result = []
    signatures = {}
    for name,expected in PUBLIC.items():
        if name=='dynamic':
            videos = read(DYN)['videos']
            rows = [dict(key=v['patient'],path=Path(v['path'])) for v in videos
                    if v['split'].lower().strip()=='train']
            assert len({v['patient'] for v in videos})==len(videos)
        else:
            splits = data.cohorts(name,images_only=True)
            rows = splits['train']
            assert not {r['group'] for r in rows}&{r['group'] for k in ('val','test') for r in splits[k]}
        assert len(rows)==len(set(r['key'] for r in rows))==expected
        assert len(set(r['path'] for r in rows))==expected
        signatures[name] = digest([r['key'] for r in rows])
        result.extend((name,r['path']) for r in rows)
    return result,signatures


def batches(n,epoch):
    order = random.Random(42+epoch).sample(range(n),n)
    steps = math.ceil(n/64)
    return [order[i*n//steps:(i+1)*n//steps] for i in range(steps)]


def interval(n,i,epoch):
    k = min(64,16*(n//16)) or n
    start = random.Random(42+epoch*100003+i).randrange(n-k+1)
    return start,k


def decode(item):
    name,path = item
    a = data.video(dict(path=path))
    assert a.dtype in (np.uint8,np.float16) and a.ndim==3 and a.shape[1:]==(112,112) and len(a)>0
    return name,a


def prepare(rows,ids,epoch):
    x = np.zeros((len(ids),64,112,112),dtype=np.float16)
    info = []
    for pos,i in enumerate(ids):
        name,a = rows[i]
        t,n = interval(len(a),i,epoch)
        x[pos,:n] = a[t:t+n]
        info.append((i,t,n,name,bool(a.dtype==np.uint8)))
    return torch.from_numpy(x),info


def stream(rows,groups,epoch,workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        q = collections.deque()
        for ids in groups:
            q.append(pool.submit(prepare,rows,ids,epoch))
            if len(q)>workers:
                yield q.popleft().result()
        for f in q:
            yield f.result()


def update(net,opt,batch,epoch,micro):
    x,info = batch
    x = x.cuda().float().unsqueeze(2)
    seed = 42+100003*epoch
    opt.zero_grad(set_to_none=True)
    total = 0.
    for offset in range(0,len(info),micro):
        long,short,indices = [],[],[]
        for j,(idx,_,n,_,byte) in enumerate(info[offset:offset+micro],offset):
            v = x[j,:n]
            if byte:
                v = v/255.
            if n<16:
                short.append(v)
                indices.append(idx)
            else:
                long.append(dict(record_index=idx,video=v))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            value = active_clip_loss(net,long,seed)*len(long) if long else 0
            if short:
                value = value+core.short_loss(net,short,seed,indices)*len(short)
            loss = value/len(info)
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    assert norm>0 and torch.isfinite(total)
    opt.step()
    return total.item(),norm.item()


def init():
    assert core.file_hash(core.ZERO)==core.SHA
    net,_,meta = core.load_final_model(core.ZERO,{},42)
    assert meta['source_epoch']==0 and net.forward_variant=='mid_read' and net.read_after_block==6
    assert net.token_grid==(8,14,14) and net.mask_ratio==.9 and net.research_mask=='tube'
    assert net.local_frames==16 and net.visible_spatial_tokens(0)==19 and net.norm_pix_loss
    net.cuda().train()
    return net,torch.optim.AdamW(net.parameters(),lr=.0001,betas=(.9,.95),weight_decay=.05)


def tune(rows):
    panel = [i for i,(_,a) in enumerate(rows) if len(a)>=64][:64]
    mixed = batches(len(rows),1)[:6]
    trials = []
    for micro in (16,32,64,8):
        if micro==8 and trials:break
        net,opt = init()
        try:
            torch.cuda.reset_peak_memory_stats()
            update(net,opt,prepare(rows,panel,1),1,micro)
            for workers in (1,3):
                torch.cuda.synchronize()
                start = time.monotonic()
                for b in stream(rows,mixed,1,workers):
                    update(net,opt,b,1,micro)
                torch.cuda.synchronize()
                r = dict(micro=micro,workers=workers,rate=sum(map(len,mixed))/(time.monotonic()-start),
                         peak=torch.cuda.max_memory_allocated())
                print('probe',r)
                trials.append(r)
        except torch.cuda.OutOfMemoryError:
            print('OOM',micro)
        del net,opt
        torch.cuda.empty_cache()
    return max(trials,key=lambda v:v['rate'])


def ssl(root,smoke):
    d,c = root/'result',root/'ckpt'
    for p in (d,c):p.mkdir(parents=True,exist_ok=True)
    items,ids = public()
    plan = dict(train=PUBLIC,split=ids,zero=core.SHA,smoke=smoke,epochs=1 if smoke else 400,
                batch=64,seed=42,lr=.0001,warm=40,wd=.05,betas=[.9,.95],mid_read=6,
                code=[core.file_hash(p) for p in (__file__,data.__file__,core.__file__,sys.modules[active_clip_loss.__module__].__file__)])
    bind(d/'plan.json',plan)
    stamp = digest(plan)
    if (d/'DONE.json').exists():
        return
    if smoke:
        items = [p for name in PUBLIC for p in [v for v in items if v[0]==name][:16]]
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,a in enumerate(pool.map(decode,items)):
            rows.append(a)
            if i%500==0:print('TRAIN loaded',i)
    print('lengths',collections.Counter(min(len(a)//16,4) for _,a in rows))
    if not (d/'tuning.json').exists():
        core.save(d/'tuning.json',dict(micro=16,workers=1) if smoke else tune(rows))
    cfg = read(d/'tuning.json')
    net,opt = init()
    path = c/'resume.pt'
    start = 0
    if path.exists():
        state = torch.load(path,map_location='cpu',weights_only=False)
        assert state['identity']==stamp
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start = state['epoch']
        del state
    for epoch in range(start+1,plan['epochs']+1):
        begin = time.monotonic()
        groups = batches(len(rows),epoch)
        info,total = [],0.
        torch.manual_seed(42+epoch)
        for j,batch in enumerate(stream(rows,groups,epoch,cfg['workers'])):
            t = epoch-1+j/len(groups)
            lr = .0001*(min(1.,(t+1)/40) if t<40 else .5*(1+math.cos(math.pi*(t-40)/360)))
            opt.param_groups[0]['lr'] = lr
            value,norm = update(net,opt,batch,epoch,cfg['micro'])
            info.extend(batch[1])
            total += value*len(batch[1])
            if j in (0,80):
                print('update',epoch,j+1,'loss',value,'grad',norm,'peak',torch.cuda.max_memory_allocated())
        assert sorted(i[0] for i in info)==list(range(len(rows)))
        seconds = time.monotonic()-begin
        report = dict(epoch=epoch,seconds=seconds,lr=lr,rate=len(info)/seconds,
                      eta_hours=seconds*(plan['epochs']-epoch)/3600,loss=total/len(info),
                      order=digest(info),steps=len(groups),samples=collections.Counter(v[3] for v in info),
                      frames={k:sum(v[2] for v in info if v[3]==k) for k in PUBLIC})
        if not smoke:assert report['samples']==PUBLIC
        print(report)
        core.save(d/f'epoch_{epoch:04d}.json',report)
        state = dict(identity=stamp,epoch=epoch,model=net.state_dict())
        if smoke or epoch%100==0:
            core.save(c/f'epoch_{epoch:04d}.pt',state)
        if smoke or epoch%5==0:
            core.save(path,dict(state,optimizer=opt.state_dict()))
        if smoke:
            saved = torch.load(path,map_location='cpu',weights_only=False)
            assert saved['identity']==stamp
            net.load_state_dict(saved['model'])
            opt.load_state_dict(saved['optimizer'])
            update(net,opt,prepare(rows,groups[0],2),2,cfg['micro'])
    files = sorted(c.glob('epoch_*.pt'))
    assert len(files)==(1 if smoke else 4)
    core.save(d/'DONE.json',dict(identity=stamp,checkpoints={v.name:core.file_hash(v) for v in files}))


def source(u):
    root = u/'ssl'
    plan = read(root/'result/plan.json')
    done = read(root/'result/DONE.json')
    assert not plan['smoke'] and plan['epochs']==400 and plan['zero']==core.SHA
    assert plan['train']==PUBLIC and done['identity']==digest(plan)
    path = root/'ckpt/epoch_0400.pt'
    sha = done['checkpoints'][path.name]
    assert core.file_hash(path)==sha
    return dict(epoch=400,sha=sha,identity=done['identity'])


def check(u,base):
    assert base.resolve()==(u/'base'/base.name).resolve()
    lock = read(base/'result/VAL_LOCK.json')
    plan = read(base/'result/plan.json')
    assert plan['name']==base.name and not plan['smoke'] and lock['identity']==digest(plan)
    if plan.get('arm') == 'G-Adapt':
        from tools.gems_adapt import adapted_source
        assert base.name == 'GEMS_LV'
        assert plan['adapted'] == lock['pretraining'] == adapted_source(u)
    else:
        assert plan['unified']==lock['pretraining']==source(u)
    assert 'TEST' in read(base/'result/DONE.json')
    return lock


def private_cache(private):
    data.PRIVATE = cache = private/'cache/GEMS_LV'
    assert core.file_hash(cache/'DONE.json')==GEMS
    meta = read(cache/'DONE.json')
    assert meta['complete'] and meta['views']==407 and meta['rows']==206
    for k,v in meta['files'].items():
        p = cache/k
        assert core.file_hash(p if p.is_file() else cache/'targets'/k)==v


def ft(u,name,private,smoke,*,adapted=False):
    root = u/('smoke' if smoke else 'base')/name
    d = root/'result'
    for p in (d,root/'ckpt'):p.mkdir(parents=True,exist_ok=True)
    if adapted:
        from tools.gems_adapt import adapted_source
        assert name == 'GEMS_LV'
        stamp = adapted_source(u)
        weights = u/'adapt/ckpt/epoch_0080.pt'
    else:
        stamp = source(u)
        weights = u/'ssl/ckpt/epoch_0400.pt'
    if name=='GEMS_LV':private_cache(private)
    splits = data.cohorts(name)
    summary = data.summary(splits)
    if name=='GEMS_LV':
        assert [summary[s]['groups'] for s in data.SPLITS]==[162,20,21]
        summary.update(cache_sha256=GEMS)
    else:
        assert digest([r['key'] for r in splits['train']])==read(u/'ssl/result/plan.json')['split'][name]
    ce = name=='CardiacNet'
    plan = dict(unified=stamp,name=name,split=summary,smoke=smoke,cardiac_ce=ce,
                select='min joint_loss',code=core.file_hash(__file__))
    if adapted:
        plan.update(arm='G-Adapt', adapted=plan.pop('unified'))
    bind(d/'plan.json',plan)
    if (d/'DONE.json').exists():return
    def groups(s):
        rows = splits[s]
        if smoke:
            assert s=='train'
            keys = list(dict.fromkeys(r.get('case',r['group']) for r in rows))[:8]
            rows = [r for r in rows if r.get('case',r['group']) in keys]
        for r in rows:r['pixels'] = data.video(r)
        return core.cases(name,rows)
    net,_,_ = core.load_final_model(core.ZERO,{},42)
    net.load_state_dict(load(weights,stamp['sha'],stamp['identity'],stamp['epoch']))
    torch.manual_seed(42)
    model = core.heads(net,name)
    train = groups('train')
    val = train if smoke else groups('val')
    best = core.train(model,train,val,root,smoke,digest(plan),cardiac_ce=ce)
    lock = dict(identity=digest(plan),pretraining=stamp,finetuning=best)
    if not smoke:
        metrics = [read(f) for f in sorted(d.glob('ft_*.json'))]
        assert best['epoch']==min(metrics,key=lambda r:r['val']['joint_loss']['mean'])['epoch']
        bind(d/'VAL_LOCK.json',lock)
        test = groups('test')
        assert len(test)==summary['test']['cases']
        lock['TEST'] = core.evaluate(model,test)
        print('TEST aggregate',lock['TEST'])
    core.save(d/'DONE.json',lock)


if __name__=='__main__':
    os.umask(0o077)
    data.cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('private',type=Path)
    parser.add_argument('stage',choices=['ssl','CardiacNet','GEMS_LV','EchoNSTE-MI'])
    parser.add_argument('mode',choices=['smoke','run'])
    args = parser.parse_args()
    smoke = args.mode=='smoke'
    if args.stage=='ssl':
        ssl(args.root/('ssl_smoke' if smoke else 'ssl'),smoke)
    else:
        ft(args.root,args.stage,args.private,smoke)
