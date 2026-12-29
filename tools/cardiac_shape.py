"""PAH from predicted full-cine geometry; never opens annotations for inference."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research_pipeline import native_field
from research_pipeline.spatial_exit import SpatialExit,registered
from tools import run_full_cohort as core,full_cohorts as data
from tools.cohort_classification import metrics
from tools.run_cardiac_ce import bind,digest,load,NAME,OLD


def measure(p):
    h,w = p.shape[-2:]
    y,x = torch.meshgrid(torch.arange(h,device=p.device,dtype=p.dtype),
                         torch.arange(w,device=p.device,dtype=p.dtype),indexing='ij')
    mass = p.sum((-1,-2))
    avg = lambda a:(p*a).sum((-1,-2))/mass.clamp_min(1e-6)
    u,v = avg(x),avg(y)
    a,b,c = avg(x*x)-u*u,avg(y*y)-v*v,avg(x*y)-u*v
    gap = ((a-b).square()+4*c.square()).sqrt()
    ratio = ((a+b+gap+2).clamp_min(2)/(a+b-gap+2).clamp_min(2)).sqrt()
    return torch.stack([mass/(h*w),mass/mass.sum(1,keepdim=True).clamp_min(1e-6),ratio],1)


def summarize(t):
    lo,mid,hi = torch.quantile(t,t.new_tensor([.1,.5,.9]),dim=0)
    return torch.cat([t[:,0].mean(0),t[:,1].mean(0),(hi[0]-lo[0])/hi[0].clamp_min(1e-5),
                      mid[2],hi[1]-lo[1],hi[2]-lo[2]])


@torch.no_grad()
def video(net,layer,r,field,reader=None):
    r = dict(r,pixels=core.video(r))
    record = r['records'][r['key']]
    meta = record['outputs']['224']
    image = np.load(data.CACHE/NAME/meta['rel'],mmap_mode='r',allow_pickle=False)
    fit = meta['fit_yxhw']
    assert len(image)==len(r['pixels'])
    box = fit
    if field:
        image = native_field.read(data.ROOT/NAME/record['source'],record,fit,image,range(len(image)))
        box = native_field.projected_fit(fit)
    i,j,h,w = fit
    desc,stats = [],[]
    state = None
    bb = net['backbone']
    for t in range(0,len(image),16):
        gray = torch.tensor(image[t:t+16],device='cuda',dtype=torch.float32)
        clip = core.pad(core.frames(r,t,len(gray)))
        out = bb.stream_clip(clip[None].expand(-1,-1,bb.in_chans,-1,-1),state)
        state = out['final_state']
        frames = out['frame_outputs'].mean(2)[:,:len(gray)]
        grid = registered(out['features'][0],r['fit'],box)
        z = layer(gray,grid.repeat_interleave(2,0)[:len(gray)])
        if field:
            z = native_field.restore(z)
        prob = z[:,:,i:i+h,j:j+w].softmax(1)[:,1:]
        if reader is not None:
            reader.push(net,frames,prob.mean((-1,-2)),t+len(gray)==len(image))
        else:
            desc.append(frames)
            stats.append(measure(prob))
    if reader is not None:
        return reader.reports
    g = torch.cat(desc,1).mean(1)
    x = summarize(torch.cat(stats))
    assert len(torch.cat(stats))==len(image) and torch.isfinite(x).all()
    return x.cpu().numpy(),net['PAH'](g).item(),net['ASD'](g).item()


def collect(net,layer,rows,field):
    start = time.monotonic()
    x,p,a = map(np.array,zip(*(video(net,layer,r,field) for r in rows)))
    # Targets and acquisition strata are joined strictly after the predictions.
    y = []
    for r in rows:
        labels = {}
        for task,keys in r['links']['task_members'].items():
            values = {int(Path(r['records'][k]['source']).parent.name==task) for k in keys}
            assert len(values)==1
            labels[task] = values.pop()
        y.append([labels['PAH'],labels.get('ASD',-1)])
    common = np.array([r['records'][r['key']]['thw'][1:]==[600,800] for r in rows])
    return x,p,a,np.array(y),common,time.monotonic()-start


def report(batch,state):
    x,p,a,y,common,seconds = batch
    z = ((x-state['center'])/state['scale'])@state['weight']+state['bias']
    sigmoid = lambda v:1/(1+np.exp(-np.clip(v,-80,80)))
    f = (2*sigmoid(p)+sigmoid(z))/3
    fused = np.log(f.clip(1e-12,1-1e-12))-np.log1p(-f.clip(1e-12,1-1e-12))
    def compare(ids):
        return {k:metrics(y[ids,0],v[ids]) for k,v in [('parent',p),('shape',z),('fusion',fused)]}
    idx = y[:,1]>=0
    return dict(n=len(y),seconds=seconds,all=compare(np.ones(len(y),bool)),common=compare(common) if common.any() else None,
                ASD=metrics(y[idx,1],a[idx]) if idx.any() else None)


def run(args):
    torch.set_num_threads(1)
    core.cv2.setNumThreads(1)
    smoke = args.mode=='smoke'
    root = args.dest/'smoke' if smoke else args.dest
    root.mkdir(parents=True,exist_ok=True)
    read = lambda p:json.loads(p.read_text())
    parent = args.source/NAME
    base = read(parent/'result/VAL_LOCK.json')
    assert base['finetuning']['sha']==OLD and base['identity']==digest(read(parent/'result/plan.json'))
    splits = data.cohorts(NAME)
    assert data.summary(splits)==read(parent/'result/plan.json')['split']
    def selected(folder):
        p = args.exits/folder/NAME
        lock = read(p/'result/VAL_LOCK.json')
        plan = read(p/'result/plan.json')
        assert plan['source']==base and not plan['smoke'] and digest(plan)==lock['identity']
        assert lock['val']==core.file_hash(p/'result/val.json')
        return lock
    plain,local = selected('semantic'),selected('field')
    field = local['dice']>=plain['dice']+.002
    choice = local if field else plain
    plan = dict(smoke=smoke,field=field,parent=base,plain=plain,local=local,C=.05,blend=[2,1],
                code=[core.file_hash(f) for f in (__file__,native_field.__file__,core.__file__,data.__file__,
                      sys.modules[SpatialExit.__module__].__file__)])
    bind(root/'plan.json',plan)
    if (root/'DONE.json').exists():return
    bb,_,_ = core.load_final_model(core.ZERO,{},42)
    net = core.heads(bb,NAME)
    net.load_state_dict(load(parent/'ckpt/ft_selected.pt',OLD,base['identity'],19))
    layer = SpatialExit(5).cuda()
    path = args.exits/('field' if field else 'semantic')/NAME/'ckpt/best.pt'
    layer.load_state_dict(load(path,choice['sha'],choice['identity'],choice['epoch']))
    net.eval()
    layer.eval()
    get = lambda split:collect(net,layer,splits[split][:32] if smoke else splits[split],field)
    if not (root/'VAL_LOCK.json').exists():
        train = get('train')
        x = train[0].astype(float)
        center,scale = x.mean(0),x.std(0).clip(1e-6)
        clf = LogisticRegression(C=.05,max_iter=500).fit((x-center)/scale,train[3][:,0])
        state = dict(center=center.tolist(),scale=scale.tolist(),weight=clf.coef_[0].tolist(),bias=clf.intercept_[0])
        result = report(train if smoke else get('val'),state)
        core.save(root/'val.json',result)
        p,f = [result['all'][k] for k in ('parent','fusion')]
        keep = f['auc']>=p['auc']+.01 and f['bce']<=p['bce']
        bind(root/'VAL_LOCK.json',dict(identity=digest(plan),val=core.file_hash(root/'val.json'),state=state,keep=keep))
    lock = read(root/'VAL_LOCK.json')
    assert lock['identity']==digest(plan) and lock['val']==core.file_hash(root/'val.json')
    if not smoke:
        core.save(root/'test.json',report(get('test'),lock['state']))
    core.save(root/'DONE.json',{k:core.file_hash(root/(k+'.json')) for k in
              ['plan','val','VAL_LOCK']+([] if smoke else ['test'])})


if __name__=='__main__':
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    for k in ('source','exits','dest'):
        cli.add_argument(k,type=Path)
    cli.add_argument('mode',choices=['smoke','run'])
    run(cli.parse_args())
