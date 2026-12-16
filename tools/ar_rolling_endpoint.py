"""Post-lock scoring for B1 and FT21. Keep TEST behind a durable selection."""
import csv

import numpy as np
import torch

from research_pipeline.artifacts import file_hash, mark_done, verify_done, write_json
from research_pipeline.engine import csv_rows
from research_pipeline.metrics import summarize
from tools.evaluate_patch8_test import locked_checkpoint
from tools.ar_rolling_stats import compare_rows, read_table, timings, paired
from tools.run_ar_ef_geometry import locked_windows
from tools.run_ar_ef_pairing import dataset
from tools.run_ar_rolling import diagnostic, model, opaque, frames
from tools.run_patch8_stage_a import lock_selection, read, verify_inputs
from utils.final_temporal_data import build_manifest


def standard(nets,data,starts,dest):
    if verify_done(dest):
        return read(dest/'metrics.json')
    # E0 single and five may share windows. Only encode each (patient,start) once per net.
    keys = list(dict.fromkeys((r['patient'],r['start']) for group in starts for r in group))
    pred = {name:{} for name in nets}
    for i in range(0,len(keys),16):
        batch = keys[i:i+16]
        video = torch.stack([frames(data.cases[p],s,64) for p,s in batch]).cuda()
        rows = [dict(video=x,prefix_frames=0) for x in video]
        for name,net in nets.items():
            pred[name].update(zip(batch,(net(rows)*100).tolist()))
        if i%512==0:
            print(dest,'unique standard W64',i+len(batch),len(keys),flush=True)
    info = {}
    for policy,group in zip(('single','five'),starts):
        results = [dict(case=opaque(r['patient']),target=r['target'],start=r['start'],
                    **{name:values[(r['patient'],r['start'])] for name,values in pred.items()}) for r in group]
        csv_rows(dest/(policy+'.csv'),results)
        stats = {name:summarize([dict(patient=r['case'],prediction=r[name],target=r['target'])
                                 for r in results],'ef') for name in pred}
        info[policy] = {name:summary for name,(summary,_) in stats.items()}
        info[policy]['B1_minus_AR_mae_ci'] = paired(*[
            np.array([row['absolute_error'] for row in stats[k][1]]) for k in ('B1','AR')])[0,2:].tolist()
    write_json(dest/'metrics.json',info)
    mark_done(dest,['single.csv','five.csv','metrics.json'])
    return info


def rolling_metrics(directory,cases):
    if not verify_done(directory):
        raise ValueError('Incomplete rolling results')
    with (directory/'paired.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    if {r['case']:float(r['target']) for r in rows}!={opaque(c['patient']):c['ef'] for c in cases}:
        raise ValueError('Mismatch in rolling cases')
    info = {}
    for horizon in (128,192,256):
        matched = [r for r in rows if int(r['horizon'])>=horizon]
        if not matched:
            continue
        y = np.array([float(r['target']) for r in matched])
        record = dict(n=len(y))
        for mode in ('continuous','reset'):
            p = np.array([[float(r[f'{mode}_{t}']) for t in range(64,horizon+1,16)] for r in matched])
            e = p-y[:,None]
            if not np.isfinite(e).all():
                raise ValueError('Invalid prediction')
            record[mode] = dict(mae_by_read=np.abs(e).mean(0).tolist(),bias_by_read=e.mean(0).tolist(),
                                mae_first_five=float(abs(e[:,:5].mean(1)).mean()),
                                mae_instant_2_5=float(abs(e[:,1:5]).mean()),
                                mae_last=float(abs(e[:,-1]).mean()),bias_last=float(e[:,-1].mean()))
        info[str(horizon)] = record
    return info


def evaluate(cfg,args,ref,manifest,dest):
    formal = locked_checkpoint(args.root,args.tag,'B1')
    d,s,path,request = formal
    if s.get('smoke') or s.get('synthetic') or verify_inputs(d)['source']!=file_hash(ref[3]['source']):
        raise ValueError('Unmatched or non-formal B1')
    if request['config']['adapter']!='research_pipeline.ar_rolling:build':
        raise ValueError('Unexpected training adapter')
    lock_selection(dest/'TEST_LOCK.json',dict(checkpoints={name:file_hash(item[2]) for name,item in
                   [('AR',ref),('B1',formal)]},selected_epoch=s['selected_epoch'],criterion='VAL mean5 MAE',
                   metric_sets=['rolling real128/192/256','E0 single and uniform five'],precision='FP32'))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    nets = {k:model(ref[2],'ef',torch.device('cuda')) for k in ('AR','B1')}
    state = torch.load(path,map_location='cpu',weights_only=False)
    if state['epoch']!=s['selected_epoch']:
        raise ValueError('Wrong selected epoch')
    nets['B1'].load_state_dict(state['model'],strict=True)
    seed = cfg['data']['seed']
    report, files = {}, ['protocol.json','TEST_LOCK.json','results.json']
    dev = {c['patient'] for split in ('train','val') for c in manifest[split]}
    for split in ('val','test'):
        if split=='test':
            manifest = build_manifest(args.data_root,seed=seed,recent_frames=64,local_frames=16,
                                      max_prefix=0,splits=('test',))
            if (read(args.e0/'test_manifest_lock.json')['sha256']!=manifest['manifest_sha256']
                    or dev.intersection(c['patient'] for c in manifest[split])):
                raise ValueError('Test identity changed or supervised overlap')
        data = dataset(manifest,split,seed)
        base = args.e0/('e0_'+split)
        if not verify_done(base) or read(base/'summary.json')['checkpoint_sha256']!=file_hash(ref[2]):
            raise ValueError('Missing locked original E0 reference')
        starts = locked_windows(base,data)
        cases = sorted([data.cases[r['patient']] for r in data.records if data.cases[r['patient']]['frames']>=128],
                       key=lambda c:opaque(c['patient']))
        result, tables = {}, {}
        with torch.inference_mode():
            for name,net in nets.items():
                here = dest/split/name
                prev = dest.parent/'A'/'AR'
                if split=='val' and name=='AR' and verify_done(prev):
                    protocol = read(prev.parent/'protocol.json')
                    if protocol['ar']!=file_hash(ref[2]) or protocol['manifest']!=file_hash(cfg['data']['manifest']):
                        raise ValueError('Wrong earlier VAL diagnostic')
                    here = prev
                else:
                    diagnostic(net,cases,here)
                    files.append(f'{split}/{name}/DONE.json')
                result[name] = rolling_metrics(here,cases)
                result[name]['timing'] = timings(read(here/'timing.json'))
                result[name]['source_sha256'] = file_hash(here/'paired.csv')
                tables[name] = read_table(here)
            for title,x,y,a,b in [('B1_continuous_minus_reset','B1','B1','continuous','reset'),
                                  ('AR_continuous_minus_reset','AR','AR','continuous','reset'),
                                  ('B1_minus_AR_continuous','B1','AR','continuous','continuous'),
                                  ('B1_continuous_minus_AR_reset','B1','AR','continuous','reset'),
                                  ('B1_minus_AR_reset','B1','AR','reset','reset')]:
                csv_rows(dest/split/(title+'.csv'),compare_rows(tables[x],tables[y],a,b))
                files.append(f'{split}/{title}.csv')
            result['standard'] = standard(nets,data,starts,dest/split/'standard')
            files.append(f'{split}/standard/DONE.json')
        write_json(dest/split/'summary.json',result)
        files.append(f'{split}/summary.json')
        report[split] = result
        print(split,'continuous',result['B1']['128']['continuous'],flush=True)
    write_json(dest/'results.json',report)
    mark_done(dest,files)
