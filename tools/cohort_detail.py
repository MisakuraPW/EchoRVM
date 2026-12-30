"""Independent true-224 segmentation exit for two frozen cohort models."""
import argparse
import collections
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import zipfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research_pipeline import native_field,spatial_exit
from research_pipeline.frame_scale import Scale
from tools import full_cohorts as data, run_full_cohort as core
from tools.run_cardiac_ce import bind, digest, load


class Detail(Scale):
    def forward(self, gray, coarse):
        return coarse + super().forward(gray,coarse.softmax(1))


def align(z, small, large):
    # Pixel centres are relative to each fit, not the padded canvas.
    y,x,h,w = small
    a,b,c,d = large
    i = torch.arange(224,device=z.device)+.5
    v,u = torch.meshgrid((y+(i-a)*h/c)/56-1,(x+(i-b)*w/d)/56-1,indexing='ij')
    grid = torch.stack([u,v],-1).expand(len(z),-1,-1,-1)
    return F.grid_sample(z,grid,padding_mode='border',align_corners=False)


def complete(y):
    return np.count_nonzero(y)>=1000


def unique(items,counts):
    masks,conflict = {},set()
    for t,y in items:
        if not y.any():
            continue
        if t in masks:
            if not np.array_equal(masks[t],y):
                conflict.add(t)
            else:
                counts['duplicates'] += 1
        else:
            masks[t] = y
    counts['conflicts'] += len(conflict)
    return {k:v for k,v in masks.items() if k not in conflict}


def native(r,targets):
    if 'records' in r:
        for keys in r['links']['task_members'].values():
            for key in keys:
                if r['records'][key]['annotation_status']!='byte_verified':
                    continue
                t = targets[key]
                n,h,w = t['thw']
                assert n==len(r['pixels']) and t['step_y']==1
                with zipfile.ZipFile(data.ROOT/t['path']) as z:
                    for i in range(n):
                        y = np.frombuffer(z.read(f'{i:06d}.bin'),np.int8).reshape(h,w)
                        assert y.min()>=0 and y.max()<=4
                        if y.any():
                            yield i,y.astype(np.uint8)
                break
    else:
        z,members,annotations = targets
        for t in annotations[r['key']]:
            raw = z.read(members[t['mask_ordinal']])
            mask = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
            yield t['frame0'],(mask>0).astype(np.uint8)


def native_for_scoring(masks,times,keep,split,smoke,native_loss=False):
    # Smoke reuses TRAIN as the scoring split and never opens held-out masks.
    if split=='train' and not smoke and not native_loss:
        return None
    return [masks[times[k]] for k in keep]


def target(y,fit):
    i,j,h,w = fit
    t = np.zeros((224,224),np.uint8)
    t[i:i+h,j:j+w] = cv2.resize(y,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    return t


@torch.no_grad()
def extract(net,name,rows,archive,smoke,split,semantic=False,field=False,temporal=False,native_loss=False):
    root = data.CACHE/name if name=='CardiacNet' else data.PRIVATE
    count = collections.Counter()
    groups = []
    if name=='CardiacNet':
        targets = {t['key']:t for t in data.lines(root/'native_targets/index.jsonl')}
    else:
        idx = {t['key']:t for t in data.lines(root/'index.jsonl')}
        selected = {r['key'] for r in rows}
        ann = collections.defaultdict(list)
        for t in data.lines(root/'targets/endpoints.jsonl'):
            if t['cine'] in selected and t['mask_ok']:
                ann[t['cine']].append(t)
        targets = archive,archive.infolist(),ann
        truth224 = np.load(root/'targets/masks224.npy',mmap_mode='r')
    cases = core.cases(name,rows)
    if smoke:
        cases = [case for case in cases if any(r['masks'] for r in case)][:6]
    for i,case in enumerate(cases):
        group = []
        for r in case:
            r['pixels'] = core.video(r)
            masks = unique(native(r,targets),count)
            if name=='CardiacNet':
                full = {t:y for t,y in masks.items() if complete(y)}
                count['nonempty_before_filter'] += len(masks)
                count['complete_before_resize'] += len(full)
                if split=='train':
                    masks = full
            record = r['records'][r['key']] if name=='CardiacNet' else idx[r['key']]
            meta = record['outputs']['224']
            fit = meta['fit_yxhw']
            image = np.load(root/meta['rel'],mmap_mode='r',allow_pickle=False)
            assert image.shape==(len(r['pixels']),224,224)
            if field and (masks or smoke or split!='train'):
                indices = sorted(masks) if split=='train' and not smoke else range(len(image))
                if temporal and split=='train' and not smoke:
                    indices = sorted({i for ids in spatial_exit.past_indices(indices) for i in ids if i>=0})
                start = time.perf_counter()
                image = native_field.read(data.ROOT/name/record['source'],record,fit,image,indices)
                count['source_seconds'] += time.perf_counter()-start
                count['source_frames'] += len(indices)
            captured = []
            if semantic:
                hook = net['seg'].register_forward_pre_hook(lambda _,args:captured.append(args[0]))
            try:
                tokens,ef,z,y = core.trajectory(net,r,0)
            finally:
                if semantic:
                    hook.remove()
            r['frozen'] = nonseg(net,r,tokens,ef)
            r['detail_fit'] = fit
            r['gray'] = image
            if masks:
                key = lambda t:t[0] if isinstance(t,tuple) else t
                loc = {key(t):j for j,t in enumerate(r['masks'])}
                times = sorted(masks)
                assert set(times)<=set(loc)
                planes = [loc[t] for t in times]
                for t in times:
                    assert np.array_equal(data.resize(masks[t],r['fit'],True),
                                          y[loc[t]].cpu().numpy())
                truth = np.stack([target(masks[t],fit) for t in times])
                if name=='GEMS_LV':
                    for t in ann[r['key']]:
                        if t['frame0'] in masks:
                            assert np.array_equal(truth[times.index(t['frame0'])],truth224[t['target_row0']])
                keep = np.flatnonzero(truth.any((1,2)))
                count['empty_after_fit'] += len(times)-len(keep)
                count['native_frames'] += len(times)
                count['valid224_frames'] += len(keep)
                if split!='train':
                    keep = np.arange(len(times))
                if len(keep):
                    coarse = z[[planes[k] for k in keep]]
                    indices = [times[k] for k in keep]
                    if temporal:
                        missing = np.full((224,224),-1,np.float16)
                        frames = np.stack([[image[t] if t>=0 else missing for t in row]
                                           for row in spatial_exit.past_indices(indices)])
                    else:
                        frames = np.stack([image[t] for t in indices])
                    item = (torch.as_tensor(frames,device='cuda').float(),
                            align(coarse,r['fit'],fit),torch.as_tensor(truth[keep],device='cuda'),
                            fit,native_for_scoring(masks,times,keep,split,smoke,native_loss))
                    if semantic:
                        from research_pipeline.spatial_exit import registered
                        features, = captured
                        assert len(features)==len(z)
                        box = native_field.projected_fit(fit) if field else fit
                        item += (registered(features[[planes[k] for k in keep]],r['fit'],box),)
                        if field and split=='train':
                            local = np.stack([native_field.sample(masks[times[k]],fit,True) for k in keep])
                            assert local.reshape(len(local),-1).any(1).all()
                            item += (torch.as_tensor(local,device='cuda'),)
                    group.append(item)
            count['videos'] += 1
        if group:
            groups.append(group)
        if i%50==0:
            print(split,i,len(cases),flush=True)
    count.update(cases=len(cases),seg_cases=len(groups),frames=sum(len(v[0]) for g in groups for v in g))
    print(split,dict(count),flush=True)
    return groups,dict(count),cases


def nonseg(net,r,tokens,ef):
    values = [net[k](tokens).flatten() for k in r['cls']]
    if ef is not None:
        values.append(ef.flatten())
    return torch.cat(values).clone()


@torch.no_grad()
def replay(net,exit_layer,cases):
    # Issue dense outputs, including the last partial clip. Labels are not passed to the exit.
    count = frames = 0
    times = []
    for case in cases:
        for r in case:
            for i in range(0,len(r['gray']),16):
                n = min(16,len(r['gray'])-i)
                rr = dict(r,masks={})
                if i==0:
                    state = None
                    desc,reads = [],[]
                    reader = core.Online(net['ef'],'all') if 'ef' in net else None
                x = core.frames(rr,i,n)
                clip = core.pad(x).expand(-1,net['backbone'].in_chans,-1,-1)
                out = net['backbone'].stream_clip(clip[None],state)
                state = out['final_state']
                d = out['frame_outputs'].mean(2)
                desc.append(d[:,:n])
                if reader and n==16:
                    pred = reader.push(d)
                    if pred is not None:
                        reads.append(pred.squeeze())
                semantic = getattr(exit_layer,'semantic',False)
                if not semantic:
                    native_logits = net['seg'](out['features'][0],14).float()
                gray = torch.tensor(r['gray'][i:i+n],device='cuda',dtype=torch.float32)
                torch.cuda.synchronize()
                start = time.perf_counter()
                if getattr(exit_layer,'temporal',False):
                    if i==0:
                        tail = gray[:0]
                    buffer = torch.cat([tail,gray])
                    gray = spatial_exit.gather(buffer,range(len(tail),len(buffer)))
                    tail = buffer[-3:].clone()
                if semantic:
                    from research_pipeline.spatial_exit import registered
                    box = r['detail_fit']
                    if getattr(exit_layer,'field',False):
                        box = native_field.projected_fit(box)
                    z = registered(out['features'][0],r['fit'],box)
                else:
                    z = align(native_logits,r['fit'],r['detail_fit'])
                z = z.repeat_interleave(2,0)[:n]
                dense = exit_layer(gray,z)
                if getattr(exit_layer,'field',False):
                    dense = native_field.restore(dense)
                mask = dense.argmax(1)
                torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*1000)
                frames += len(mask)
            tokens = torch.cat(desc,1).float()
            if reader and not reads:
                reads.append(net['ef'](tokens).squeeze()*100)
            value = nonseg(net,r,tokens.mean(1),torch.stack(reads).mean() if reads else None)
            assert torch.equal(value,r['frozen'])
            count += len(value)
    return dict(equal_outputs=count,frames=frames,detail_ms_p50_p95=np.percentile(times,[50,95]).tolist())


def restore_logits(out,fit,shape):
    i,j,h,w = fit
    return F.interpolate(out[:,:,i:i+h,j:j+w],size=shape,mode='bilinear',align_corners=False)


def frame_loss(pred,y):
    p = pred.softmax(1)[:,1:]
    t = F.one_hot(y,pred.size(1)).movedim(-1,1).float()[:,1:]
    dice = (2*(p*t).sum((2,3))+1e-5)/((p+t).sum((2,3))+1e-5)
    valid = t.sum((2,3))>0
    fg = 1-(dice*valid).sum(1)/valid.sum(1)
    ce = F.cross_entropy(pred,y,reduction='none').mean((1,2))
    return fg+.3*ce


def loss(net,batch):
    xs,zs,ys,weights = [],[],[],[]
    native_targets = []
    for group in batch:
        for x,z,y,*extra in group:
            if getattr(net,'semantic',False):
                z = extra[2]
                if getattr(net,'field',False):
                    x,z,y = native_field.jitter(x,z,extra[3],random.uniform(.96,1.04),
                                                random.uniform(-.04,.04),random.uniform(-.04,.04))
                missing = x[...,:1,:1]<0
                x = (x*random.uniform(.9,1.1)+random.uniform(-.025,.025)).clamp(0,1).masked_fill(missing,-1.)
            # One horizontal reflection for the whole video and both resolutions.
            flip = random.random()<.5
            if getattr(net,'native_loss',False):
                fit,masks = extra[:2]
                assert len(masks)==len(y) and all(m.dtype==np.uint8 and complete(m) for m in masks)
                native_targets.append((fit,masks,flip))
            if flip:
                x,z,y = [v.flip(-1) for v in (x,z,y)]
            xs.append(x)
            zs.append(z)
            ys.append(y)
            weights.extend([1/(len(batch)*len(group)*len(y))]*len(y))
    pred = net(torch.cat(xs),torch.cat(zs))
    y = torch.cat(ys).long()
    values = frame_loss(pred,y)
    if native_targets:
        terms = []
        for out,(fit,masks,flip) in zip(pred.split([len(v) for v in ys]),native_targets):
            # Undo reflection before cropping: odd horizontal padding is asymmetric.
            restored = restore_logits(out.flip(-1) if flip else out,fit,masks[0].shape)
            labels = torch.as_tensor(np.stack(masks),device=pred.device,dtype=torch.long)
            terms.append(frame_loss(restored,labels))
        values = .5*(values+torch.cat(terms))
    return values@pred.new_tensor(weights)


@torch.no_grad()
def score(net,groups,native_space=False,complete_only=False):
    totals,patients,parts = [],[],collections.defaultdict(list)
    pad = np.zeros(5,np.int64)
    frames = 0
    for group in groups:
        values = []
        for x,z,y,fit,masks,*extra in group:
            if getattr(net,'semantic',False):
                z = extra[0]
            if complete_only:
                keep = [i for i,m in enumerate(masks) if complete(m)]
                if not keep:
                    continue
                x,z,y,masks = x[keep],z[keep],y[keep],[masks[i] for i in keep]
            out = net(x,z) if net is not None else z
            i,j,h,w = fit
            c = out.size(1)
            field = getattr(net,'field',False)
            if native_space:
                if field:
                    out = native_field.restore(out,fit,masks[0].shape)
                else:
                    out = restore_logits(out,fit,masks[0].shape)
                y = torch.as_tensor(np.stack(masks),device=x.device)
            else:
                if field:
                    out = native_field.restore(out)
                valid = y.any((1,2)).bool()
                if not valid.any():
                    continue
                out,y = out[valid],y[valid]
            frames += len(y)
            pred = out.argmax(1)
            if not native_space:
                border = torch.ones_like(y,dtype=torch.bool)
                border[:,i:i+h,j:j+w] = False
                pad[:c] += torch.bincount(pred[border],minlength=c).cpu().numpy()
            hist = torch.stack([torch.bincount((a.long()*c+b).flatten(),minlength=c*c)
                                for a,b in zip(y,pred)]).view(-1,c,c).cpu().numpy()
            totals.append(hist.sum(0))
            for m in hist:
                for k in range(1,c):
                    if m[k].sum():
                        d = 2*m[k,k]/(m[k].sum()+m[:,k].sum())
                        parts[k].append(d)
                        values.append(d)
        if values:
            patients.append(np.mean(values))
    m = np.sum(totals,axis=0)
    classes = {str(k):float(np.mean(v)) for k,v in parts.items()}
    return dict(frames=frames,cases=len(patients),dice=float(np.mean(patients)),classes=classes,macro=float(np.mean(list(classes.values()))),
                confusion=m.tolist(),padding=None if native_space else pad[:c].tolist())


def spatial_rate(epoch):
    if epoch<=3:
        return .001*epoch/3
    return .00001+.000495*(1+math.cos(math.pi*(epoch-3)/57))


def fit(net,train,val,dest,ckpt,stamp,smoke,complete_only):
    semantic = getattr(net,'semantic',False)
    limit,patience = (60,10) if semantic else (30,6)
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    path = ckpt/'resume.pt'
    epoch,chosen,best,history = 0,0,-1.,[]
    if path.exists():
        old = torch.load(path,map_location='cpu',weights_only=False)
        assert old['stamp']==stamp
        net.load_state_dict(old['model'])
        opt.load_state_dict(old['optimizer'])
        epoch,chosen,best,history = [old[k] for k in ('epoch','chosen','best','history')]
    elif not getattr(net,'semantic',False):
        x,z,*_ = train[0][0]
        with torch.no_grad():
            assert torch.equal(net(x,z),z)
    while epoch<(1 if smoke else limit) and epoch-chosen<patience:
        epoch += 1
        if semantic:
            opt.param_groups[0]['lr'] = spatial_rate(epoch)
        random.seed(42+epoch)
        order = random.sample(train,len(train))
        net.train()
        total = 0.
        start = time.perf_counter()
        for i in range(0,len(order),8):
            batch = order[i:i+8]
            opt.zero_grad(set_to_none=True)
            # Accumulate by case to bound activation memory for long annotated videos.
            for group in batch:
                value = loss(net,[group])
                (value/len(batch)).backward()
                total += value.item()
            assert torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)>0
            opt.step()
        metric = score(net.eval(),val,complete_only=complete_only)['dice']
        if metric>best:
            best,chosen = metric,epoch
            core.save(ckpt/'best.pt',dict(model=net.state_dict(),identity=stamp,epoch=epoch))
        report = dict(epoch=epoch,loss=total/len(order),dice=metric,chosen=chosen,seconds=time.perf_counter()-start)
        if semantic:
            report['lr'] = spatial_rate(epoch)
        history.append(report)
        print(report,flush=True)
        core.save(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                   stamp=stamp,chosen=chosen,best=best,history=history))
    core.save(dest/'history.json',history)
    return dict(epoch=chosen,sha=core.file_hash(ckpt/'best.pt'),dice=best,identity=stamp)


def report(net,exit_layer,bundle):
    groups,counts,cases = bundle
    answer = dict(counts=counts,online=replay(net,exit_layer,cases),
                grid224=dict(parent=score(None,groups),detail=score(exit_layer,groups)),
                native=dict(parent=score(None,groups,True),detail=score(exit_layer,groups,True)))
    if 'complete_before_resize' in counts and groups[0][0][4] is not None:
        for key,native_space in [('complete224',False),('complete_native',True)]:
            answer[key] = dict(parent=score(None,groups,native_space,True),
                               detail=score(exit_layer,groups,native_space,True))
    return answer


def temporal_gate(new,old):
    a,b = [m['complete_native']['detail'] for m in (new,old)]
    return (new['complete224']['detail']['dice']>=old['complete224']['detail']['dice']+.002
            and a['dice']>=b['dice']
            and all(a['classes'][k]>=b['classes'][k]-.005 for k in ('1','2','3','4')))


def run(args):
    assert not args.field or args.semantic
    if args.temporal:
        assert args.semantic and not args.field
        p = args.temporal/'shape'
        choice = json.loads((p/'plan.json').read_text())
        prior = json.loads((p/'VAL_LOCK.json').read_text())
        assert not choice['smoke'] and prior['identity']==digest(choice)
        args.field = choice['field']
        ref = args.temporal/('field' if args.field else 'semantic')/args.name/'result/val.json'
        assert core.file_hash(ref)==choice['local' if args.field else 'plain']['val']
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    name,smoke = args.name,args.mode=='smoke'
    root = (args.dest/'smoke' if smoke else args.dest)/name
    result,ckpt = root/'result',root/'ckpt'
    for folder in (result,ckpt):
        folder.mkdir(parents=True,exist_ok=True)
    source = args.source/name
    read = lambda p:json.loads(p.read_text())
    native_loss = getattr(args,'native_loss',None)
    if native_loss:
        assert name=='CardiacNet' and args.semantic and args.equal_source and not args.field and not args.temporal
    train_check = smoke and bool(getattr(args,'equal_source',None)) and not native_loss
    locked = read(source/'result'/('TRAIN_CHECK.json' if train_check else 'VAL_LOCK.json'))
    parent = read(source/'result/plan.json')
    assert parent['smoke']==train_check and digest(parent)==locked['identity']
    archive = None
    if name=='GEMS_LV':
        data.PRIVATE = args.private/'cache/GEMS_LV'
        assert parent['split']['cache_sha256']==core.file_hash(data.PRIVATE/'DONE.json')
        archive = zipfile.ZipFile(args.private/'full.zip')
    splits = data.cohorts(name)
    assert all(parent['split'][s]==v for s,v in data.summary(splits).items())
    net,_,_ = core.load_final_model(core.ZERO,{},42)
    net = core.heads(net,name)
    weights = source/'ckpt/ft_selected.pt'
    if args.stable:
        from tools import gems_stable
        assert name=='GEMS_LV' and not args.semantic
        locked,weights = gems_stable.stable_source(args.stable,locked,getattr(args,'unified',None),
            train_check=smoke and getattr(args,'contrast_check',False))
    best = locked['finetuning']
    net.load_state_dict(load(weights,best['sha'],locked['identity'],best['epoch']))
    net.eval().requires_grad_(False)
    torch.manual_seed(42)
    if args.semantic:
        from research_pipeline import spatial_exit
        from tools.run_cardiac_ce import OLD
        assert name=='CardiacNet'
        if getattr(args,'equal_source',None):
            from tools.unified_cr import source as ssl_source
            assert not args.field and not args.temporal and not args.unified
            assert parent['arm'] in ('C-Equal','C-Deploy') and parent['cardiac_ce']
            if parent['arm']=='C-Deploy':
                assert not train_check and parent['selection']['enabled']
                assert best['epoch']==parent['selection']['window']['epoch']
            assert locked['pretraining']==parent['unified']==ssl_source(args.equal_source)
            assert train_check or (native_loss and smoke) or 'TEST' in read(source/'result/DONE.json')
        elif getattr(args,'unified',None):
            from tools.unified_cr import check
            assert locked==check(args.unified,source) and parent['cardiac_ce']
        else:
            assert best['sha']==OLD and best['epoch']==19
        layer = spatial_exit.SpatialExit(core.CLASSES[name],bool(args.temporal)).cuda()
        layer.field = args.field
        if native_loss:
            assert parent['arm']=='C-Deploy' and best['epoch']==16 and best['sha']==native_loss['parent']
            layer.native_loss = True
    else:
        layer = Detail(core.CLASSES[name]).cuda()
    plan = dict(source=locked,smoke=smoke,name=name,seed=42,
                code=[core.file_hash(p) for p in (__file__,core.__file__,data.__file__,
                      sys.modules[Scale.__module__].__file__)],params=sum(p.numel() for p in layer.parameters()),
                min_native_foreground=1000 if name=='CardiacNet' else None,
                selection='highest eligible patient mean Dice at 224; first tie; AdamW .0003 batch8 max30 patience6')
    if args.semantic:
        plan.update(semantic=core.file_hash(spatial_exit.__file__),
                    selection='highest complete patient Dice at 224; first tie; AdamW batch8 warm3 .001 cosine .00001 max60 patience10')
    if args.field:
        plan.update(field=core.file_hash(native_field.__file__),box=[36,44,144,144])
    if args.temporal:
        assert choice['parent']==locked
        plan.update(temporal=3,source_choice=choice['local' if args.field else 'plain'],
                    gray_state_bytes=3*224*224*4)
    if args.stable:
        plan.update(stable_code=core.file_hash(gems_stable.__file__))
    if native_loss:
        plan.update(native_loss=native_loss)
    bind(result/'plan.json',plan)
    if (result/'DONE.json').exists():
        return
    get = lambda split:extract(net,name,splits[split],archive,smoke,split,args.semantic,args.field,bool(args.temporal),bool(native_loss))
    lock = result/'VAL_LOCK.json'
    if not lock.exists():
        train = get('train')
        if native_loss and not smoke:
            counts = train[1]
            assert counts['seg_cases']==229 and counts['frames']==counts['complete_before_resize']==1143
            assert not counts['empty_after_fit'] and not counts['conflicts']
        val = train if smoke else get('val')
        chosen = fit(layer,train[0],val[0],result,ckpt,digest(plan),smoke,name=='CardiacNet' and not smoke)
        layer.load_state_dict(load(ckpt/'best.pt',chosen['sha'],digest(plan),chosen['epoch']))
        detail = report(net,layer.eval(),val)
        assert abs(detail.get('complete224',detail['grid224'])['detail']['dice']-chosen['dice'])<1e-7
        core.save(result/'training_counts.json',train[1])
        core.save(result/'val.json',detail)
        if args.temporal and not smoke:
            original = json.loads(ref.read_text())
            chosen['keep'] = temporal_gate(detail,original)
        if native_loss and not smoke:
            from tools.cardiac_native_loss import REFERENCE, decision
            ref = REFERENCE/'result/val.json'
            assert core.file_hash(ref)==native_loss['val']
            chosen['decision'] = decision(detail,read(ref))
        bind(lock,dict(chosen,val=core.file_hash(result/'val.json')))
        del train,val
    choice = read(lock)
    assert choice['val']==core.file_hash(result/'val.json') and choice['identity']==digest(plan)
    layer.load_state_dict(load(ckpt/'best.pt',choice['sha'],digest(plan),choice['epoch']))
    if not smoke:
        core.save(result/'test.json',report(net,layer.eval(),get('test')))
    names = ['plan','training_counts','history','val','VAL_LOCK']+([] if smoke else ['test'])
    core.save(result/'DONE.json',{k:core.file_hash(result/(k+'.json')) for k in names})


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('name',choices=['CardiacNet','GEMS_LV'])
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('mode',choices=['smoke','run'])
    parser.add_argument('--private',type=Path)
    parser.add_argument('--semantic',action='store_true')
    parser.add_argument('--field',action='store_true')
    parser.add_argument('--temporal',type=Path)
    parser.add_argument('--stable',type=Path)
    parser.add_argument('--unified',type=Path)
    run(parser.parse_args())
