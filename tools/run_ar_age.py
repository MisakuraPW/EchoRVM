"""Paired E-age replay followed conditionally by a single low-LR E2 fit."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline.ar_early_adapt import age_read,B1_SHA,E1_SHA
from research_pipeline.artifacts import file_hash,layout,mark_done,run_lock,verify_done,write_json
from research_pipeline.cli import execute
from research_pipeline.config import safe_name,validate
from research_pipeline.engine import csv_rows
from tools.ar_rolling_stats import paired,read_table,compare_rows
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_ar_early import SCORE,probe,endpoint
from tools.run_ar_ef_pairing import dataset
from tools.run_ar_rolling import ROOT,FS,model,opaque,frames
from tools.run_ar_rolling_ft import plan,SSL
from tools.run_patch8_stage_a import read,lock_selection,verify_inputs
from utils.final_temporal_data import build_manifest

RULE = dict(split='val',group_loss_max=.20,groups=['under50','50plus'],
            age_gain_min=.05,single_loss_max=.03,early_margin=.10,mature_margin=.05,
            score=SCORE,bootstrap='5000 patient pairs, percentile, seed 20261215')


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read_both(net,x):
    if x.size(1)!=64:
        raise ValueError('One true prefix required')
    state,parts = None,[]
    answers = {}
    for end in (16,32,48,64):
        out = net.backbone.stream_clip(x[:,end-16:end],state)
        state = out['final_state']
        parts.append(out['frame_outputs'].mean(2))
        if end==16:
            continue
        cache = torch.cat(parts,1)
        normal = net.head(cache,0)
        age = age_read(net.head,cache)
        if end==64 and not torch.equal(normal,age):
            raise ValueError('Full FIFO should be identical')
        answers[end] = torch.stack([normal,age],1)*100
    return answers


def index(rows):
    result = {r['case']:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError('Duplicate cases')
    return result


def contrast(rows,left,right,use64=False):
    y = np.array([float(r['target']) for r in rows])
    diffs = []
    for key in (left,right):
        times = [64,64] if use64 and key==right else [32,48]
        err = np.array([[float(r[f'{key}_{t}']) for t in times] for r in rows])-y[:,None]
        diffs.append(np.column_stack((abs(err),abs(err).mean(1),err)))
    out = {}
    for group,mask in [('all',np.isfinite(y)),('under40',y<40),('40to50',(40<=y)&(y<50)),
                       ('under50',y<50),('50plus',y>=50)]:
        if mask.any():
            values = paired(*(d[mask] for d in diffs))
            out[group] = dict(n=int(mask.sum()),**{
                name:dict(left=v,right=w,delta=d,lo=lo,hi=hi)
                for name,(v,w,d,lo,hi) in zip(('mae32','mae48','mean','bias32','bias48'),values)})
    return out


def safe(change):
    return all(change[k]['mean']['delta']<=RULE['group_loss_max'] for k in RULE['groups'])


def age_decision(delta,gap):
    d = delta['all']
    age = bool(safe(delta) and d['mean']['delta']<=-RULE['age_gain_min'] and
               max(d[k]['delta'] for k in ('mae32','mae48'))<=RULE['single_loss_max'])
    stop = bool(age and max(gap['all'][k]['delta'] for k in ('mae32','mae48'))<=RULE['early_margin']
                and all(delta[g][k]['delta']<=0 for g in RULE['groups'] for k in ('mae32','mae48')))
    return dict(parent='B1',age=age,skip_e2=stop,group_safe=bool(safe(delta)),split='val')


def safety_check(delta,gap,changes):
    results = {r['metric']:float(r['delta']) for r in changes if int(r['horizon'])==128 and r['group']=='all'}
    stable = max(results['instant_2_5_mae'],results['mean5_mae'])<=RULE['mature_margin']
    return dict(split='val',group_safe=bool(safe(delta)),mature_stable=bool(stable),
                candidate=bool(safe(delta) and stable and gap['all']['mae48']['delta']<=RULE['early_margin']))


def sealed(args):
    locks = {}
    for name,tag,sha in [('B1',args.b1,B1_SHA),('E1',args.e1,E1_SHA)]:
        d,s,path,_ = locked_checkpoint(ROOT,tag,name)
        if (s['selected_epoch']!=13 or file_hash(path)!=sha or s['smoke'] or s['synthetic']
            or verify_inputs(d)['source']!=SSL):
            raise ValueError('Expected original supervised parents')
        run = ROOT/'result'/tag/'rolling'
        if read(run/'TEST_LOCK.json')['checkpoints'][name]!=sha:
            raise ValueError('Wrong sealed checkpoint')
        locks[name] = path
    return locks


def age_split(args,nets,cases,split,dest):
    here = dest/split
    if verify_done(here):
        return read(here/'report.json')
    old = ROOT/'result'/args.e1/'rolling'/split/'E1'
    if not verify_done(old):
        raise ValueError('Unverified E1 reference')
    previous = index(table(old/'prefix.csv'))
    if len(cases)!=len(previous) or set(previous)!={opaque(c['patient']) for c in cases}:
        raise ValueError('Wrong prefix population')
    here.mkdir(exist_ok=True)
    rows = []
    start = time.perf_counter()
    largest = 0.
    for i in range(0,len(cases),8):
        batch = cases[i:i+8]
        x = torch.stack([frames(c,0,64) for c in batch]).cuda()
        values = {k:{t:v.tolist() for t,v in read_both(net,x).items()} for k,net in nets.items()}
        for j,c in enumerate(batch):
            key = opaque(c['patient'])
            r = previous[key]
            if float(r['target'])!=float(c['ef']) or float(r['fps'])!=float(c['fps']):
                raise ValueError('Mismatched target or FPS')
            row = dict(case=key,target=c['ef'],fps=c['fps'])
            for k,ref in [('B1','parent'),('E1','E1')]:
                for t in (32,48,64):
                    normal,age = values[k][t][j]
                    largest = max(largest,abs(float(r[f'{ref}_{t}'])-normal))
                    row[f'{k}_{t}'],row[f'{k}age_{t}'] = normal,age
            rows.append(row)
        if i%128==0 or len(rows)==len(cases):
            print('age',split,len(rows),len(cases),round(time.perf_counter()-start,2),flush=True)
    if largest>.001:
        raise ValueError(f'Prefix replay failed: {largest}')
    report = dict(n=len(rows),max_replay_pp=largest,full_fifo_bitwise_equal=True,
        seconds=time.perf_counter()-start,acquisition_saved_s_p10_p50_p90={
        str(t):np.percentile([(64-t)/float(r['fps']) for r in rows],[10,50,90]).tolist() for t in (32,48)})
    for k in nets:
        report[k] = dict(change=contrast(rows,k+'age',k),vs_B1_64=contrast(rows,k+'age','B1',True))
    csv_rows(here/'prefix.csv',rows)
    write_json(here/'report.json',report)
    mark_done(here,['prefix.csv','report.json'])
    return report


def replay(args,ref,manifest,locks,seed,dest):
    if verify_done(dest):
        return read(dest/'decision.json')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    nets = {}
    for name,path in locks.items():
        net = model(ref[2],'ef',torch.device('cuda'))
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
        nets[name] = net.eval().requires_grad_(False)
    dev = {c['patient'] for k in ('train','val') for c in manifest[k]}
    for split,n in [('val',1279),('test',1267)]:
        if split=='test':
            decision = read(dest/'decision.json')
            lock_selection(dest/'TEST_LOCK.json',dict(weights=[B1_SHA,E1_SHA],decision=decision))
            manifest = build_manifest(args.data_root,seed=seed,recent_frames=64,local_frames=16,
                                      max_prefix=0,splits=('test',))
            if (read(args.e0/'test_manifest_lock.json')['sha256']!=manifest['manifest_sha256']
                    or dev.intersection(c['patient'] for c in manifest[split])):
                raise ValueError('Wrong TEST population')
        data = dataset(manifest,split,seed)
        cases = sorted([data.cases[r['patient']] for r in data.records],key=lambda c:opaque(c['patient']))
        if len(cases)!=n:
            raise ValueError('Unexpected population')
        with torch.inference_mode():
            r = age_split(args,nets,cases,split,dest)
        if split=='val':
            decision = age_decision(r['B1']['change'],r['B1']['vs_B1_64'])
            lock_selection(dest/'decision.json',decision)
            print('E-age VAL lock',decision,flush=True)
    mark_done(dest,['protocol.json','val/DONE.json','test/DONE.json','decision.json','TEST_LOCK.json'])
    return decision


def additional(args,decision,split,result,here):
    base = ROOT/'result'/args.e1/'rolling'/split
    age = ROOT/'result'/args.tag/'age'/split
    if not verify_done(age) or not verify_done(base/'E1'):
        raise ValueError('Unverified prefix references')
    rows = table(here/'prefix.csv')
    old = index(table(age/'prefix.csv'))
    if set(index(rows))!=set(old):
        raise ValueError('Cases changed')
    for row in rows:
        ref = old[row['case']]
        if abs(float(row['target'])-float(ref['target']))>1e-6:
            raise ValueError('Target drift')
        for t in (32,48,64):
            if abs(float(row[f'parent_{t}'])-float(ref[f'B1_{t}']))>.001:
                raise ValueError('B1 replay drift')
        row.update(ref)
    report = dict(vs_B1_64=contrast(rows,'E2','B1',True))
    for name in ['B1','E1']+(['B1age'] if decision['age'] else []):
        report['vs_'+name] = contrast(rows,'E2',name)
    report['saved_seconds'] = read(age/'report.json')['acquisition_saved_s_p10_p50_p90']
    folder = here.parent
    files = []
    if split=='val':
        gate = safety_check(report['vs_B1'],report['vs_B1_64'],table(folder/'E2_minus_parent_continuous.csv'))
        lock_selection(folder/'decision.json',gate)
        files.append('val/decision.json')
    result['early_contrasts'] = report
    csv_rows(folder/'E2_minus_E1_continuous.csv',compare_rows(read_table(here),read_table(base/'E1'),
                                                              'continuous','continuous'))
    files.append(split+'/E2_minus_E1_continuous.csv')
    for name in ('single','five'):
        info = result['standard'][name]
        info['E1'] = read(base/'standard/metrics.json')[name]['E1']
    return files


def configure_e2(cfg,path,decision):
    stage = cfg['stages'][0]
    stage.update(id='E2',early_parent='B1',source=str(path),template=stage['source'],ssl_sha=SSL,age=decision['age'])
    cfg['adapter'] = 'research_pipeline.ar_early_adapt:build'
    cfg['training'].update(lr=2e-6,monitor='val_loss')
    if not cfg.get('smoke'):
        cfg['training'].update(epochs=8,patience=4)
    return validate(cfg)


def check_order(args,dest):
    history = table(dest.parent/'E2/metrics.csv')
    base = table(ROOT/'result'/args.b1/'B1/metrics.csv')
    matched = []
    for i,row in enumerate(history):
        old = base[i+13]
        if (int(row['epoch'])!=i+1 or int(old['epoch'])!=i+14
                or row['window_sequence_sha256']!=old['window_sequence_sha256']):
            raise ValueError('E2 source order diverged from B1')
        matched.append(dict(epoch=i+1,B1_epoch=i+14,sha256=row['window_sequence_sha256']))
    lock_selection(dest/'matched.json',dict(matches=matched))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    p.add_argument('--b1',type=safe_name,default='ar_rolling_20261217')
    p.add_argument('--e1',type=safe_name,default='ar_early_20261217')
    p.set_defaults(cpu=False,stage_a_root=FS/'outputs_cr_stage_a',stage_a_tag='patch8_stage_a_v1_AR',
                   root=ROOT,data_root=Path('/root/autodl-tmp/datasets/EchoNet-Dynamic'),
                   e0=FS/'outputs_ar_ef_pairing/result/ef_pair_20261125/ef_pairing')
    args = p.parse_args()
    if len({args.tag,args.b1,args.e1})!=3:
        raise ValueError('Use a new tag')
    cfg,ref,manifest = plan(args)
    locks = sealed(args)
    print('E-age / E2',RULE,flush=True)
    if args.action=='plan':
        return
    root = layout(cfg)['result']
    smoke = args.action=='smoke'
    if shutil.disk_usage(ROOT).free<5*1024**3:
        raise OSError('Insufficient free space')
    with run_lock(root/'queue'):
        if smoke:
            decision = dict(parent='B1',age=True,skip_e2=False,smoke=True)
        else:
            dest = root/'age'
            dest.mkdir(exist_ok=True)
            lock_selection(dest/'protocol.json',dict(rule=RULE,code=file_hash(__file__),B1=B1_SHA,E1=E1_SHA,
                b1=args.b1,e1=args.e1,precision='FP32',input='same source 0:64; original vs right-aligned',
                mature='identical from 64, retain sealed mature evaluations',
                skip='both early within .10 of B1@64 and no loss at either read in either safety group'))
            decision = replay(args,ref,manifest,locks,cfg['data']['seed'],dest)
            if decision['skip_e2']:
                print('E-age met fast stop. No E2 training.',flush=True)
                return
            torch.cuda.empty_cache()
        cfg = configure_e2(cfg,locks['B1'],decision)
        dest = root/'rolling'
        dest.mkdir(exist_ok=True)
        if verify_done(dest):
            return
        lock_selection(dest/'protocol.json',dict(config=cfg,rule=RULE,decision=decision,code=file_hash(__file__),
            template=SSL,actual_initialization=B1_SHA,optimizer='fresh AdamW LR=2e-6',selection=SCORE))
        if smoke:
            probe(cfg,str(locks['B1']),dest)
            torch.cuda.empty_cache()
        execute(cfg,only=['E2'])
        if smoke:
            mark_done(dest,['protocol.json','probe.json'])
            return
        check_order(args,dest)
        endpoint(args,cfg,manifest,decision,ref,dest,candidate='E2',initial_sha=B1_SHA,
                 extra=lambda *a:additional(args,decision,*a))


if __name__=='__main__':
    main()
