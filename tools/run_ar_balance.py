"""Mutually exclusive follow-ups to B1, decided from locked VAL only."""
import argparse
import csv
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
from research_pipeline.artifacts import file_hash, layout, mark_done, run_lock, verify_done, write_json
from research_pipeline.cli import execute
from research_pipeline.config import safe_name, validate
from research_pipeline.engine import csv_rows
from research_pipeline.metrics import summarize
from tools.ar_rolling_endpoint import rolling_metrics
from tools.ar_rolling_stats import read_table, compare_rows, paired, timings
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_ar_ef_pairing import dataset
from tools.run_ar_ef_geometry import locked_windows
from tools.run_ar_rolling import model, frames, diagnostic, opaque, ROOT, FS
from tools.run_ar_rolling_ft import plan, probe, SSL
from tools.run_patch8_stage_a import read, lock_selection, verify_inputs
from utils.final_temporal_data import build_manifest


def gate(report):
    b,a = (report[k]['128']['continuous'] for k in ('B1','AR'))
    first = b['mae_by_read'][0]-a['mae_by_read'][0]
    standard = report['standard']['single']['B1']['mae_pp']-3.91349
    update = b['mae_instant_2_5']-a['mae_instant_2_5']
    choice = None if update>=0 else ('B2' if max(first,standard)>=.05 else 'B2Q')
    return dict(first_delta=first,standard_delta=standard,update_delta=update,
                launch=choice is not None,choice=choice,split='val')


def score_standard(net,base,data,starts,dest,arm,reference='B1'):
    if not verify_done(base):
        raise ValueError('Missing original standard results')
    if verify_done(dest):
        return read(dest/'metrics.json')
    keys = list(dict.fromkeys((r['patient'],r['start']) for group in starts for r in group))
    pred = {}
    for i in range(0,len(keys),16):
        batch = keys[i:i+16]
        x = torch.stack([frames(data.cases[p],s,64) for p,s in batch]).cuda()
        pred.update(zip(batch,(net([dict(video=v,prefix_frames=0) for v in x])*100).tolist()))
        if i%512==0:
            print('standard',dest,i,len(keys),flush=True)
    result = {}
    for name,group in zip(('single','five'),starts):
        with (base/(name+'.csv')).open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        if len(rows)!=len(group):
            raise ValueError('Reference count changed')
        for row,r in zip(rows,group):
            if (row['case'],int(row['start']),float(row['target']))!=(opaque(r['patient']),r['start'],r['target']):
                raise ValueError('Reference window mismatch')
            row[arm] = pred[(r['patient'],r['start'])]
        csv_rows(dest/(name+'.csv'),rows)
        errors,info = {},{}
        for k in dict.fromkeys(('AR','B1',reference,arm)):
            info[k],patients = summarize([dict(patient=r['case'],target=float(r['target']),
                                              prediction=float(r[k])) for r in rows],'ef')
            errors[k] = np.array([r['absolute_error'] for r in patients])
        for k in ('AR',reference):
            info[arm+'_minus_'+k+'_mae_ci'] = paired(errors[arm],errors[k])[0,2:].tolist()
        result[name] = info
    write_json(dest/'metrics.json',result)
    mark_done(dest,['metrics.json','single.csv','five.csv'])
    return result


def endpoint(cfg,args,ref,manifest,previous,dest):
    arm = args.arm
    d,s,path,req = locked_checkpoint(args.root,args.tag,arm)
    if (verify_inputs(d)['source']!=SSL or s.get('smoke') or s.get('synthetic')
            or req['config']['adapter']!=cfg['adapter']):
        raise ValueError('Unmatched B2')
    lock_selection(dest/'TEST_LOCK.json',dict(selected_epoch=s['selected_epoch'],arm=arm,weight=file_hash(path),
        criterion='VAL MAE five-read mean',parent_lock=file_hash(previous/'TEST_LOCK.json'),precision='fp32'))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = model(ref[2],'ef',torch.device('cuda'))
    if arm=='B2Q':
        from research_pipeline.ar_rolling_query import QueryTask
        net = QueryTask(net).eval().requires_grad_(False)
    weights = torch.load(path,map_location='cpu',weights_only=False)
    if weights['epoch']!=s['selected_epoch']:
        raise ValueError('Wrong selected checkpoint')
    net.load_state_dict(weights['model'],strict=True)
    seed = cfg['data']['seed']
    report,files = {},['protocol.json','TEST_LOCK.json','results.json']
    dev = {c['patient'] for split in ('train','val') for c in manifest[split]}
    for split in ('val','test'):
        if split=='test':
            manifest = build_manifest(args.data_root,seed=seed,recent_frames=64,local_frames=16,
                                      max_prefix=0,splits=('test',))
            if (read(args.e0/'test_manifest_lock.json')['sha256']!=manifest['manifest_sha256']
                    or dev.intersection(c['patient'] for c in manifest[split])):
                raise ValueError('Changed TEST or population overlap')
        data = dataset(manifest,split,seed)
        e0 = args.e0/('e0_'+split)
        if not verify_done(e0):
            raise ValueError('Invalid E0')
        starts = locked_windows(e0,data)
        cases = sorted([data.cases[r['patient']] for r in data.records if data.cases[r['patient']]['frames']>=128],
                       key=lambda c:opaque(c['patient']))
        here = dest/split/arm
        with torch.inference_mode():
            diagnostic(net,cases,here)
            result = {arm:rolling_metrics(here,cases),
                      'standard':score_standard(net,previous/split/'standard',data,starts,dest/split/'standard',arm)}
        result[arm]['timing'] = timings(read(here/'timing.json'))
        x = read_table(here)
        for k in ('AR','B1',arm):
            source = here if k==arm else previous/split/k
            if k=='AR' and split=='val' and not source.exists():
                source = previous.parent/'A'/'AR'
            if not verify_done(source):
                raise ValueError('Reference unavailable')
            table = compare_rows(x,read_table(source),'continuous','reset' if k==arm else 'continuous')
            name = arm+'_continuous_minus_reset' if k==arm else f'{arm}_minus_{k}_continuous'
            csv_rows(dest/split/(name+'.csv'),table)
            files.append(f'{split}/{name}.csv')
        report[split] = result
        write_json(dest/split/'summary.json',result)
        files.extend([f'{split}/summary.json',f'{split}/{arm}/DONE.json',f'{split}/standard/DONE.json'])
    write_json(dest/'results.json',report)
    mark_done(dest,files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    p.add_argument('--parent',type=safe_name,required=True)
    p.add_argument('--arm',choices=['B2','B2Q'],default='B2')
    p.set_defaults(cpu=False,stage_a_root=FS/'outputs_cr_stage_a',stage_a_tag='patch8_stage_a_v1_AR',
                   root=ROOT,data_root=Path('/root/autodl-tmp/datasets/EchoNet-Dynamic'),
                   e0=FS/'outputs_ar_ef_pairing/result/ef_pair_20261125/ef_pairing')
    args = p.parse_args()
    parent = ROOT/'result'/args.parent
    previous = parent/'rolling'
    if args.tag==args.parent:
        raise ValueError('Use a separate B2 tag')
    if not (previous/'val/summary.json').exists():
        raise ValueError('Waiting for B1 locked VAL')
    decision = gate(read(previous/'val/summary.json'))
    print(decision,flush=True)
    if args.action=='plan' or args.arm!=decision['choice']:
        return
    if not (previous/'DONE.json').exists() or not verify_done(parent/'compact'):
        raise ValueError('Wait for B1 and compact cache probe')
    # No TEST artifact is read to decide the launch.
    if file_hash(previous/'val/summary.json')!=read(previous/'DONE.json')['val/summary.json']:
        raise ValueError('B1 VAL integrity failure')
    cfg,ref,manifest = plan(args)
    cfg['stages'][0]['id'] = args.arm
    cfg['adapter'] = ('research_pipeline.ar_rolling_balance:build' if args.arm=='B2'
                      else 'research_pipeline.ar_rolling_query:build')
    cfg = validate(cfg)
    dest = layout(cfg)['result']/'rolling'
    with run_lock(dest):
        if verify_done(dest):
            return
        if shutil.disk_usage(ROOT).free<5*1024**3:
            raise OSError('Insufficient free space')
        lock_selection(dest/'protocol.json',dict(config=cfg,ssl=SSL,decision=decision,
            source_val=file_hash(previous/'val/summary.json'),reference=args.parent,code=file_hash(__file__),
            selection='VAL MAE of five-read mean; earliest tie'))
        if args.action=='smoke':
            probe(cfg,ref[3]['source'],dest)
            torch.cuda.empty_cache()
        execute(cfg,only=[args.arm])
        if args.action=='smoke':
            mark_done(dest,['protocol.json','gradient_check.json'])
            return
        endpoint(cfg,args,ref,manifest,previous,dest)


if __name__=='__main__':
    main()
