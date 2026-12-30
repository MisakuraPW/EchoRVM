"""One locked LV segmentation path, independent cine extrema, fixed direct/geometry blend."""
import argparse
import collections
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d,median_filter
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.cohort_detail import Detail,align,core,data,load,digest,bind

NAME = 'GEMS_LV'


def shape(y,fit):
    i,j,h,w = fit
    mask = y[i:i+h,j:j+w].astype(np.uint8)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    if n<=1:
        return (0.,0.,0.)
    k = 1+stats[1:,cv2.CC_STAT_AREA].argmax()
    area = stats[k,cv2.CC_STAT_AREA]
    axis = max(cv2.minAreaRect(cv2.findNonZero((labels==k).astype(np.uint8)))[1])
    side = max(h,w)
    return (area/side**2,axis/side,area/max(1,mask.sum()))


def beats(features,fps,*,accepted=None):
    # Smoothing locates extrema only. Measure each contraction on real local observations.
    x = np.asarray(features,dtype=float)
    valid = (x[:,0]>.001)&(x[:,1]>.04)&(x[:,2]>.65)
    if valid.sum()<5 or len(x)<fps*.3:
        return None
    t = np.arange(len(x))
    area = np.interp(t,t[valid],x[valid,0])
    smooth = gaussian_filter1d(median_filter(area,3),max(1,fps*.035))
    options = dict(distance=max(1,int(fps*.32)),prominence=.05*np.median(smooth))
    peaks = find_peaks(smooth,**options)[0]
    valleys = find_peaks(-smooth,**options)[0]
    cycles = []
    for idx,a in enumerate(peaks):
        end = peaks[idx+1] if idx+1<len(peaks) else len(x)
        candidates = valleys[(valleys>a)&(valleys<end)]
        if not len(candidates):
            continue
        b = candidates[0]
        if not .10<=(b-a)/fps<=.70 or valid[a:b+1].mean()<.9:
            continue
        if np.max(np.abs(np.diff(area[a:b+1])))>.45*np.median(area):
            continue
        pair = []
        for u in (a,b):
            near = valid & (np.abs(t-u)<=max(1,round(.025*fps)))
            if near.any():
                pair.append(np.median(x[near,:2],axis=0))
        if len(pair)==2 and pair[0][0]>pair[1][0]:
            cycles.append(pair)
            if accepted is not None:
                accepted.append((pair,smooth[a],smooth[b]))
    return np.median(cycles,axis=0) if cycles else None


def proxy(pair):
    # Independent per-view median ED-like/ES-like measurements, not synchronized images.
    a = np.stack(pair,axis=1)
    v = a[:,:,0].prod(1)/a[:,:,1].min(1).clip(1e-6)
    return 100*(1-v[1]/max(v[0],1e-8))


def calibrate(keys,index):
    path = data.PRIVATE/'targets'
    labels = np.load(path/'ef_pct.npy',mmap_mode='r')
    masks = np.load(path/'masks224.npy',mmap_mode='r')
    pairs = []
    for r in data.lines(path/'cycles.jsonl'):
        views = r['views']
        if set(views)!={'A2CH','A4CH'} or not all(v['cine'] in keys for v in views.values()):
            continue
        if not r['has_consistent_ef'] or not r['mask_check_all']:
            continue
        measured = []
        for v in views.values():
            fit = index[v['cine']]['outputs']['224']['fit_yxhw']
            measured.append([shape(masks[v[k]['target_row0']],fit)[:2] for k in ('ED','ES')])
        pairs.append([proxy(measured),labels[r['source_row0']]])
    x,y = np.array(pairs).T
    slope,intercept = np.polyfit(x,y,1)
    return dict(n=len(x),slope=float(slope),intercept=float(intercept))


@torch.no_grad()
def cine(net,layer,r,info,*,accepted=None):
    x = core.frames(r)
    reader = core.Online(net['ef'],'all')
    meta = info['outputs']['224']
    gray = np.load(data.PRIVATE/meta['rel'],mmap_mode='r') if layer is not None else None
    fit = meta['fit_yxhw'] if layer is not None else r['fit']
    state = None
    trace,values,desc = [],[],[]
    for j,clip in enumerate(core.pad(x).split(16)):
        n = min(16,len(x)-16*j)
        out = net['backbone'].stream_clip(clip[None].expand(-1,-1,net['backbone'].in_chans,-1,-1),state)
        state = out['final_state']
        d = out['frame_outputs'].mean(2)
        desc.append(d[:,:n])
        if n==16:
            value = reader.push(d)
            if value is not None:
                values.append(value.squeeze())
        z = net['seg'](out['features'][0],14).float()
        if layer is not None:
            image = torch.tensor(gray[16*j:16*j+n],device='cuda',dtype=torch.float32)
            z = layer(image,align(z,r['fit'],fit).repeat_interleave(2,0)[:n])
        else:
            z = z.repeat_interleave(2,0)[:n]
        trace.extend(shape(mask,fit) for mask in z.argmax(1).cpu().numpy())
    assert len(trace)==len(x)
    if not values:
        values.append(net['ef'](torch.cat(desc,1).float()).squeeze()*100)
    return torch.stack(values).mean(),beats(trace,info['fps'],accepted=accepted)


def summarize(arr,coverage):
    values = np.array([case.mean(0) for case in arr])
    result = dict(n=len(values),covered=sum(coverage),fallback=len(values)-sum(coverage))
    errors = [case[:,1:]-case[:,:1] for case in arr]
    e = np.stack([abs(row).mean(0) for row in errors])
    idx = np.random.default_rng(42).integers(len(values),size=(5000,len(values)))
    for k,name in enumerate(('direct','geometry_with_fallback','fusion')):
        diff = abs(e[:,k])-abs(e[:,0])
        result[name] = dict(mae=float(e[:,k].mean()),bias=float(np.mean([r[:,k].mean() for r in errors])),
                            rmse=float(np.sqrt(np.mean([np.square(r[:,k]).mean() for r in errors]))),
                            delta_ci=np.quantile(diff[idx].mean(1),[.025,.975]).tolist())
    if any(coverage):
        result['covered_mae'] = abs(e[coverage]).mean(0).tolist()
    result['direct_std'] = float(values[:,1].std())
    result['truth_std'] = float(values[:,0].std())
    return result


def record_predictions(scores,coeff):
    predictions,coverage = [],[]
    for items in scores.values():
        direct = torch.stack([p for p,_,_,_ in items]).mean().item()
        truth = float(np.mean([y for _,y,_,_ in items]))
        views = {view:measurement for _,_,view,measurement in items}
        assert len(views)==len(items)
        ok = all(views.get(v) is not None for v in ('A2CH','A4CH'))
        geometry = direct
        if ok:
            raw = proxy([views[k] for k in ('A2CH','A4CH')])
            geometry = raw*coeff['slope']+coeff['intercept']
        coverage.append(ok)
        predictions.append([truth,direct,geometry,(direct+geometry)/2])
    return np.array(predictions),coverage


def evaluate(net,layer,rows,index,coeff):
    records,covered = [],[]
    per_record = []
    for case in core.cases(NAME,rows):
        scores = collections.defaultdict(list)
        for r in case:
            info = index[r['key']]
            r['pixels'] = core.video(r)
            pred,measurement = cine(net,layer,r,info)
            for cycle,y in r['ef']:
                scores[cycle].append((pred,y,info['view'],measurement))
        if not scores:
            continue
        estimates,flags = record_predictions(scores,coeff)
        records.append(estimates)
        covered.append(all(flags))
        per_record.extend(flags)
    return dict(summarize(records,covered),records=len(per_record),covered_records=sum(per_record))


def run(args):
    cv2.setNumThreads(1)
    data.PRIVATE = args.private/'cache/GEMS_LV'
    read = lambda p:json.loads(p.read_text())
    src,detail = args.source/NAME,args.detail/NAME
    parent = read(src/'result/VAL_LOCK.json')
    original = read(src/'result/plan.json')
    assert parent['identity']==digest(original)
    splits = data.cohorts(NAME)
    assert original['split']['cache_sha256']==core.file_hash(data.PRIVATE/'DONE.json')
    assert all(original['split'][k]==v for k,v in data.summary(splits).items())
    index = {r['key']:r for r in data.lines(data.PRIVATE/'index.jsonl')}
    weights = src/'ckpt/ft_selected.pt'
    if args.stable:
        from tools import gems_stable
        parent,weights = gems_stable.stable_source(args.stable,parent,getattr(args,'unified',None),
            train_check=args.mode=='smoke' and getattr(args,'contrast_check',False))
    best = parent['finetuning']
    base,_,_ = core.load_final_model(core.ZERO,{},42)
    net = core.heads(base.cuda(),NAME)
    net.load_state_dict(load(weights,best['sha'],parent['identity'],best['epoch']))
    net.eval().requires_grad_(False)
    smoke = args.mode=='smoke'
    root = args.dest/'smoke' if smoke else args.dest
    root.mkdir(parents=True,exist_ok=True)
    train = splits['train']
    coeff = calibrate({r['key'] for r in train},index)
    if smoke:
        keys = list(dict.fromkeys(t['group'] for t in train))[:5]
        subset = [r for r in train if r['group'] in keys]
        core.save(root/'smoke.json',evaluate(net,None,subset,index,coeff))
        return
    lock = read(detail/'result/VAL_LOCK.json')
    assert lock['val']==core.file_hash(detail/'result/val.json')
    assert read(detail/'result/plan.json')['source']==parent
    comparison = read(detail/'result/val.json')['grid224']
    use = comparison['detail']['dice']>comparison['parent']['dice']
    layer = None
    if use:
        layer = Detail(2).cuda().eval()
        layer.load_state_dict(load(detail/'ckpt/best.pt',lock['sha'],lock['identity'],lock['epoch']))
    plan = dict(source=parent,exit_lock=lock,detail=use,coeff=coeff,code=core.file_hash(__file__),
                rule='equal direct and calibrated geometry; absent bilateral evidence uses direct')
    bind(root/'plan.json',plan)
    for split in ('val','test'):
        if split=='test':
            decision = read(root/'VAL_LOCK.json')
            assert decision['val']==core.file_hash(root/'val.json') and decision['identity']==digest(plan)
        result = evaluate(net,layer,splits[split],index,coeff)
        if args.stable:
            baseline = read(args.stable/'result'/(split+'.json'))
            if split=='val':
                baseline = baseline['ema']
        else:
            baseline = (read(src/('result/ft_%04d.json'%best['epoch']))['val'] if split=='val'
                        else read(src/'result/DONE.json')['TEST'])
        assert abs(result['direct']['mae']-baseline['ef_mae_pp']['mean'])<1e-4
        core.save(root/(split+'.json'),result)
        if split=='val':
            bind(root/'VAL_LOCK.json',dict(identity=digest(plan),val=core.file_hash(root/'val.json'),
                 keep=result['fusion']['mae']<result['direct']['mae']))
    core.save(root/'DONE.json',{k:core.file_hash(root/(k+'.json')) for k in ('plan','val','VAL_LOCK','test')})


if __name__=='__main__':
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    for field in ('source','detail','private','dest'):
        cli.add_argument(field,type=Path)
    cli.add_argument('mode',choices=['smoke','run'])
    cli.add_argument('--stable',type=Path)
    cli.add_argument('--unified',type=Path)
    run(cli.parse_args())
