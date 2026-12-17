"""JO: alternating real capture origins with one jointly selected A-R checkpoint."""
import argparse
import csv
import gc
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jo as jo
from research_pipeline.artifacts import layout, file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.cli import execute
from research_pipeline.config import safe_name, validate
from research_pipeline.engine import csv_rows
from tools import run_ar_joint_stream as parent
from tools.run_ar_jd import SOURCE, JS
from tools.ar_rolling_stats import paired
from tools.run_patch8_stage_a import read, lock_selection, verify_inputs
from tools.run_ar_natural_seg import paired as seg_pairs

ROOT = parent.FS/'outputs_ar_jo'


def plan(tag,smoke):
    cfg,templates = parent.plan(tag,smoke)
    cfg['adapter'] = 'research_pipeline.ar_jo:build'
    cfg['run']['root'] = str(ROOT)
    cfg['stages'][0]['id'] = 'JO'
    if not smoke:
        original = read(SOURCE/'protocol.json')['config']
        if any(original[k]!=cfg[k] for k in ('training','runtime','data')):
            raise ValueError('A setting besides origin changed')
        # Persistence only, after validating the complete JS1 recipe.
        cfg['training']['save_epochs'] = list(range(1,cfg['training']['epochs']+1))
        print('JO persistence exception: pin each completed epoch; selection remains minimum VAL J',flush=True)
    return validate(cfg),templates


def row_map(rows,view,s=0):
    out = {}
    for r in rows:
        if r['view']!=view:
            continue
        key = r['patient'] if view=='ef' else (r['patient'],int(r['source_frame'])+s)
        if key in out:
            raise ValueError('Duplicate source')
        out[key] = r
    return out


def compare(a,b):
    if list(a)!=list(b):
        raise ValueError('Different metrics')
    diffs = paired(np.column_stack(list(a.values())),np.column_stack(list(b.values())))
    return {key:dict(JO=q,JS1=p,delta=d,lo=l,hi=h) for key,(q,p,d,l,h) in zip(a,diffs,strict=True)}


def ef0(new,old):
    a,b = [row_map(rows,'ef') for rows in (new,old)]
    if a.keys()!=b.keys() or any(a[i]['target']!=b[i]['target'] for i in a):
        raise ValueError('Changed EF labels')
    ids = sorted(k for k in a if len(a[k]['readings'])>=5)
    y = np.array([a[i]['target'] for i in ids])
    def parts(d,m):
        e = (np.array([d[i]['readings'][:5] for i in ids])-y[:,None])[m]
        return dict(instant=abs(e[:,1:]).mean(1),first=abs(e[:,0]),
                    mean5=abs(e.mean(1)),bias=e.mean(1))
    return {k:dict(n=int(m.sum()),**compare(parts(a,m),parts(b,m))) for k,m in
            [('all',np.isfinite(y)),('under40',y<40),('under50',y<50),('50plus',y>=50)]}


def perturbation(natural,late):
    a,b = row_map(natural,'ef'),row_map(late,'ef')
    ids = sorted(b)
    if not ids or not b.keys()<=a.keys() or any(a[i]['target']!=b[i]['target'] for i in ids):
        raise ValueError('Unmatched EF cohort')
    y = np.array([b[i]['target'] for i in ids])
    u,v = (np.array([r[i]['readings'][:5] for i in ids]) for r in (a,b))
    e,f = abs(u-y[:,None]),abs(v-y[:,None])
    ef = dict(instant0=e[:,1:].mean(1),instant7=f[:,1:].mean(1),
              instant_both=(e[:,1:]+f[:,1:]).mean(1)*.5,
              mean5_mae0=abs(u.mean(1)-y),mean5_mae7=abs(v.mean(1)-y),
              output_change=abs(u-v).mean(1))
    for j,t in enumerate(range(64,129,16)):
        ef[f'mae0_{t}'],ef[f'mae7_{t}'] = e[:,j],f[:,j]
        ef[f'change_{t}'] = abs(u[:,j]-v[:,j])
    x,z = row_map(natural,'seg'),row_map(late,'seg',7)
    pairs = sorted(z)
    patients = sorted({k[0] for k in pairs})
    if ([i[0] for i in pairs]!=[k for k in patients for _ in range(2)] or
            any(x[k]['target_pixels']!=z[k]['target_pixels'] for k in pairs)):
        raise ValueError('Expected the same two traces in both trajectories')
    def vec(rows,key):
        return np.array([rows[i][key] for i in pairs],dtype=float).reshape(-1,2)
    d0,d7 = vec(x,'dice'),vec(z,'dice')
    p0,p7,t = vec(x,'predicted_pixels'),vec(z,'predicted_pixels'),vec(x,'target_pixels')
    seg = dict(dice0=d0.mean(1),dice7=d7.mean(1),dice_both=(d0+d7).mean(1)*.5,
               abs_dice_change=abs(d0-d7).mean(1),abs_area_change=abs(p0-p7).mean(1),
               area_mae0=abs(p0-t).mean(1),area_mae7=abs(p7-t).mean(1),
               area_error_change=(abs(p7-t)-abs(p0-t)).mean(1))
    return (ids,patients),ef,seg


def offset_report(natural,late,coverage):
    a,x,y = perturbation(natural['JO'],late['JO'])
    b,u,v = perturbation(natural['JS1'],late['JS1'])
    if a!=b:
        raise ValueError('Different sensitivity panels')
    ne,ns = map(len,a)
    def section(data,ref):
        def within(d):
            shifts = {}
            for label,key0,key7 in [('instant','instant0','instant7'),('dice','dice0','dice7'),
                                    ('area_mae','area_mae0','area_mae7')]:
                if key0 in d:
                    _,_,delta,lo,hi = paired(d[key7],d[key0])[0]
                    shifts[label] = dict(delta=delta,lo=lo,hi=hi)
            return shifts
        return dict(metrics=compare(data,ref),JO_s7_minus_s0=within(data),JS1_s7_minus_s0=within(ref))
    return dict(ef=section(x,u),seg=section(y,v),ef_n=ne,seg_n=ns,
        ef_excluded_from_128=coverage['ef128']-ne,ef_excluded_all=coverage['ef']-ne,
        seg_excluded=coverage['seg']-ns,units='EF pp, Dice fraction, area pixels; intervals: paired 5000 patients bootstrap',
        limitation='s=7 changes observed frames and real history; abs Dice change is not a mask-to-mask score')


def load_net(net,path):
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
    net.eval()


def model_paths(cfg, dest):
    d,summary,path,_ = parent.locked_checkpoint(ROOT,cfg['run']['tag'],'JO')
    if verify_inputs(d)['source']!=jo.js.OLD or summary['smoke'] or summary['synthetic']:
        raise ValueError('Incorrect source')
    with (d/'metrics.csv').open(encoding='utf-8-sig') as f:
        first = min(csv.DictReader(f),key=lambda r:float(r['val_joint_score']))
    if summary['selected_epoch']!=int(first['epoch']):
        raise ValueError('Unexpected selection')
    orig = parent.locked_checkpoint(parent.OUTPUT,JS,'JS1')[2]
    if file_hash(orig)!=read(SOURCE/'TEST_LOCK.json')['JS1']:
        raise ValueError('Not the sealed JS1 comparison')
    lock_selection(dest/'TEST_LOCK.json',dict(epoch=summary['selected_epoch'],JO=file_hash(path),
         JS1=file_hash(orig),anchor=cfg['stages'][0]['anchor'],epoch_J=float(first['val_joint_score'])))
    return dict(JO=path,JS1=orig)


def sensitivity(net,data,paths,natural,dest,split):
    shifted = jo.OffsetSeven(data)
    late = {}
    for key,path in paths.items():
        load_net(net,path)
        late[key] = parent.eval_rows(net,shifted,split+'/s7/'+key)
    report = offset_report(natural,late,data.stats())
    print('offset',split,report['ef_n'],report['seg_n'],flush=True)
    write_json(dest/(split+'.json'),report)


def remap(d,old,new):
    return {k.replace(old,new):v for k,v in d.items()}


@torch.inference_mode()
def endpoint(cfg,templates,dest,aux):
    anchor = cfg['stages'][0]['anchor']
    paths = model_paths(cfg,dest)
    exp = parent.experiment(cfg)
    net = exp.model.eval()
    primary = not verify_done(dest)
    if primary:
        load_net(net,paths['JO'])
        i = next(i for i,c in enumerate(exp.val.cases) if c['frames']>=128)
        latency = parent.benchmark(net,templates,exp.val[i]['video'][None,:128].cuda())
        write_json(dest/'timing.json',latency)
    cached = {}
    for split in ('val','test'):
        if not primary and (aux/(split+'.json')).exists():
            continue
        data = exp.val if split=='val' else parent.heldout(cfg,exp)
        natural = {}
        for name,path in paths.items():
            load_net(net,path)
            natural[name] = parent.eval_rows(net,data,split+'/s0/'+name)
        cached[split] = data,natural
        if not primary:
            continue
        current,original = natural['JO'],natural['JS1']
        ref = parent.model(templates[1],'seg',torch.device('cpu'))
        load_net(ref,templates[3])
        seg_rows,seg = parent.seg_report(parent.eval_rows(ref.cuda(),data,split+'/S0',seg=True),
                                         current,split,anchor['seg'])
        del ref
        ef_rows,ef = parent.ef_report(current,split)
        metrics = jo.js.reduce(current,anchor)[0]
        prev = jo.js.reduce(original,anchor)[0]
        archive = read(SOURCE/(split+'.json'))['metrics']
        if any(abs(prev[k]-archive[k])>1e-6 for k in ('instant','dice_mean','mae_pp')):
            raise ValueError('JS1 replay drift')
        masks = lambda rows:[r for r in rows if r['view']=='seg']
        _,same = seg_pairs(masks(original),masks(current))
        seg_vs = {k:remap(remap(v,'S1','JO'),'S0','JS1') for k,v in same.items()}
        if split=='val':
            if abs(metrics['joint_score']-read(dest/'TEST_LOCK.json')['epoch_J'])>.02:
                raise ValueError('VAL lock drift')
            csv_rows(dest/'val_ef.csv',[remap(r,'JS1','JO') for r in ef_rows])
            csv_rows(dest/'val_seg.csv',[remap(r,'JS1','JO') for r in seg_rows])
            faster = latency['shared']['all_ms'][0]<latency['two']['all_ms'][0]
            lock_selection(dest/'decision.json',dict(split='val',faster=faster,J=metrics['joint_score'],
                           candidate=faster and metrics['joint_score']<=1))
        else:
            metrics.pop('joint_score')
        record = dict(metrics=metrics,coverage=data.stats(),seg_vs_JS1=seg_vs,ef_vs_JS1=ef0(current,original),
                      seg={k:remap(v,'JS1','JO') for k,v in seg.items()},
                      ef={k:{n:remap(s,'JS1','JO') if isinstance(s,dict) else s for n,s in v.items()}
                          for k,v in ef.items()})
        print(split,metrics,flush=True)
        write_json(dest/(split+'.json'),record)
    if primary:
        mark_done(dest,['protocol.json','TEST_LOCK.json','decision.json','timing.json',
                        'val_seg.csv','val_ef.csv','val.json','test.json'])
    lock_selection(aux/'protocol.json',dict(offset=7,identity=file_hash(dest/'TEST_LOCK.json'),
                                           code=file_hash(__file__),selection='locked s=0 only'))
    for split,(data,natural) in cached.items():
        sensitivity(net,data,paths,natural,aux,split)
    mark_done(aux,['protocol.json','val.json','test.json'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg,templates = plan(args.tag,smoke)
    print(cfg['stages'],cfg['training'],flush=True)
    if args.action=='plan':
        return
    root = layout(cfg)['result']
    dest,aux = root/'joint_stream',root/'sensitivity'
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with run_lock(dest):
        if verify_done(dest) and (smoke or verify_done(aux)):
            return
        if shutil.disk_usage(ROOT).free<(5 if smoke else 14)*1024**3:
            raise OSError('Insufficient space')
        lock_selection(dest/'protocol.json',dict(config=cfg,code=file_hash(__file__),adapter=file_hash(jo.__file__),
            weights=[file_hash(path) for path in templates],old_joint=jo.js.OLD,
            selection='minimum JS1 J at s=0, ties early. s=7 locked paired diagnostic only',
            origin='seed42 independent hashed phase, alternate zero and uniform 1..U, preserve all reports'))
        if not verify_done(dest):
            if smoke:
                parent.probe(parent.experiment(cfg),dest)
                gc.collect()
                torch.cuda.empty_cache()
            execute(cfg,only=['JO'])
            if smoke:
                mark_done(dest,['protocol.json','probe.json'])
                return
        endpoint(cfg,templates,dest,aux)


if __name__=='__main__':
    main()
