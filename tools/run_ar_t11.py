"""T11: predeclared three-cycle average on T6. One complete refit, measured against T6."""
import argparse
import gc
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline.artifacts import file_hash, run_lock, mark_done, verify_done, write_json
from research_pipeline.engine import csv_rows
from tools import run_ar_t8 as avg, run_ar_t6 as recipe
from tools.run_ar_t10 import BASE, CKPT, SEAL, TAG
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = recipe.ROOT.with_name('outputs_ar_t11')
SUMMARY = 'db2ff70f871acc6d4946db38a5447f5f75515adc9208838bfc1d87dc2884e0b3'
SOURCE = '61c7d5ecee2df544fca89f03930dc44ac8fdba2c402b62544bd5765176834993'


def prepare(tag,smoke,check):
    if (file_hash(BASE/'DONE.json')!=SEAL or not verify_done(BASE)
            or read(BASE/'TEST_LOCK.json')['T6']!=SOURCE or file_hash(CKPT/'T6.pt')!=SOURCE):
        raise ValueError('Broken T6 seal')
    decision = read(BASE/'decision.json')
    if not all(decision[k] for k in ('candidate','ef','seg','safety')):
        raise ValueError('Expected accepted T6')
    d,s,best,_ = recipe.jo.parent.locked_checkpoint(recipe.ROOT.with_name('outputs_ar_t6_joint'),TAG,'JO')
    mean = CKPT/'mean.pt'
    prior = read(BASE/'JO2.json')
    if (file_hash(d/'summary.json')!=SUMMARY or prior['identity']!=s['protocol_sha256']
            or s['epoch']!=8 or s['selected_epoch']!=8 or prior['pair']!=[7,8]
            or file_hash(best)!=prior['best_sha'] or file_hash(mean)!=prior['sha256']
            or prior['sha256']!=read(BASE/'fitted.json')['JO2']):
        raise ValueError('Wrong training trajectory')
    rows = recipe.jm.table(d/'metrics.csv')
    if rows!=recipe.jm.table(BASE/'JO.csv'):
        raise ValueError('T6 exposure mismatch')
    recipe.t6.verify_exposure(rows,recipe.jm.table(recipe.cycle.ORIGINAL/'JO/metrics.csv'))
    cfg,_ = recipe.jo.plan(tag,smoke)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if check:
        c = avg.stage_config(cfg,cfg['stages'][0])
        exp = avg.build_experiment(c,c['stage']['source'],torch.device('cpu'))
    else:
        exp = recipe.jo.parent.experiment(cfg)
    initial = recipe.jf.jf.Refiner()
    if recipe.je.signature(initial)!=read(BASE/'features.json')['initial_jf']:
        raise ValueError('Different JF initialization')
    weights,meta = avg.checked_mean(exp.model,s,best,(7,8),mean,d/'summary.json','T6 shifted JO')
    exp.model.load_state_dict(weights,strict=True)
    exp.model.eval().requires_grad_(False)
    p = dict(tag=cfg['run']['tag'],smoke=smoke,source=meta,T6=SOURCE,seal=SEAL,
             code=[file_hash(f) for f in (__file__,avg.__file__,recipe.__file__,recipe.t6.__file__,
                  recipe.cycle.__file__,recipe.decoder.__file__,recipe.jd.__file__,recipe.je.__file__,
                  recipe.jf.__file__,recipe.report.__file__,recipe.jm.__file__)],
             rule='Fixed T6 JO epochs 3-8; original 7+8 replay. Refit standard JOD/JA/JF, no head shifts.',
             gate='Same two-task VAL gate as T6, strictly relative to T6 rather than JR. One final TEST.')
    return cfg,p,exp,initial,weights


def names(x,arm='T11'):
    if isinstance(x,dict):
        return {k.replace('JR','T6').replace('JAlign',arm):names(v,arm) for k,v in x.items()}
    if isinstance(x,list):
        return [names(v,arm) for v in x]
    return {'JR':'T6','JAlign':arm}.get(x,x) if isinstance(x,str) else x


def replay(dest,rows,data,candidate='T11'):
    old = {(r['case'],int(r['end'])):r for r in recipe.jm.table(BASE/'val_ef.csv')}
    labels = {(r['case'],int(r['f'])):r for r in recipe.jm.table(BASE/'val_seg.csv') if r['model']=='T6'}
    n = {recipe.jm.opaque(c['patient']):c['frames'] for c in data.cases}
    reads,frames = {},[]
    for arm in ('JR','JAlign'):
        name = names(arm,candidate)
        for r in rows[arm]:
            case = recipe.jm.opaque(r['patient'])
            if r['view']=='ef':
                for j,y in enumerate(r['readings']):
                    key = case,64+16*j
                    prev = old[key]
                    if (int(prev['nframes'])!=n[case] or float(prev['target'])!=r['target']
                            or (name=='T6' and float(prev['T6'])!=y)):
                        raise ValueError('T6 EF mismatch')
                    record = reads.setdefault(key,dict(case=case,end=key[1],nframes=n[case],target=r['target']))
                    if name in record:
                        raise ValueError('Repeated EF read')
                    record[name] = y
            else:
                f = int(r['source_frame'])
                ref = labels[case,f]
                row = dict(t=int(r['target_pixels']),p=int(r['predicted_pixels']),tp=int(r['intersection']))
                if (ref['phase']!=r['phase'] or int(ref['t'])!=row['t']
                        or (name=='T6' and any(int(ref[k])!=v for k,v in row.items()))):
                    raise ValueError('T6 segmentation mismatch')
                frames.append(dict(case=case,f=f,phase=r['phase'],model=name,dice=r['dice'],**row))
    if (len(reads)!=9839 or reads.keys()!=old.keys() or any(len(r)!=6 for r in reads.values())
            or len(frames)!=5152 or len({(r['case'],r['f'],r['model']) for r in frames})!=5152):
        raise ValueError('Incomplete full VAL replay')
    csv_rows(dest/'val_ef.csv',list(reads.values()))
    csv_rows(dest/'val_seg.csv',frames)
    return dict(reads=len(reads),targets=len(labels),exact=True)


@torch.no_grad()
def evaluate(models,data,anchor,dest,split,smoke,*,arm='T11'):
    if split not in ('val','test') or (split=='test' and (smoke or not (dest/'TEST_LOCK.json').exists()
            or read(dest/'TEST_LOCK.json')['decision']!=file_hash(dest/'decision.json'))):
        raise ValueError('Missing VAL lock')
    # Keep the reporter's internal role keys until after the paired calculations.
    rows = {k:[] for k in models}
    start = time.perf_counter()
    for i in range(0,len(data),8):
        samples = [data[j] for j in range(i,min(i+8,len(data)))]
        for role,net in models.items():
            rows[role].extend(recipe.report.js.rows_for(samples,*recipe.live.packed(net,samples)))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(samples),len(data),round(time.perf_counter()-start,2),flush=True)
    report = recipe.report.summarize(rows,data,anchor,dest,split,True)
    if not smoke:
        prior = read(BASE/(split+'.json'))
        if (report['coverage']!=prior['coverage'] or any(report['metrics']['JR'][k]!=prior['metrics']['T6'][k]
                for k in ('instant','dice_mean','dice_global_mean','mae_pp'))):
            raise ValueError('T6 aggregate drift')
        if split=='val':
            report['replay'] = replay(dest,rows,data,arm)
            decision = recipe.t6.decision(report,'JAlign')
            lock_selection(dest/'decision.json',dict(decision,reference='T6'))
    report['seconds'] = time.perf_counter()-start
    write_json(dest/(split+'.json'),names(report,arm))


def run(cfg,p,exp,initial,weights,dest,ckpt):
    lock_selection(dest/'protocol.json',p)
    smoke = p['smoke']
    if shutil.disk_usage(ROOT).free<10*2**30:
        raise OSError('Need 10 GiB free')
    path = ckpt/'mean6.pt'
    if not path.exists():
        atomic_torch_save(dict(model=weights,provenance=p['source']),path)
    saved = torch.load(path,map_location='cpu',weights_only=False)
    if saved['provenance']!=p['source'] or avg.signature(saved['model'])!=p['source']['tensor_sha']:
        raise ValueError('Different mean on resume')
    origin = dict(p['source'],sha256=file_hash(path))
    lock_selection(dest/'Mean6.json',origin)
    shutil.copyfile(BASE/'JO.csv',dest/'JO.csv')
    anchor = cfg['stages'][0]['anchor']
    if not (dest/'initial_val.json').exists():
        with torch.no_grad():
            rows = recipe.jo.parent.eval_rows(exp.model,exp.val,'T11 initial VAL')
            metrics = recipe.jo.jo.js.reduce(rows,anchor)[0]
        if not smoke and (metrics['ef128'],metrics['patients'],metrics['source_frames'])!=(1131,1288,2576):
            raise ValueError('Incomplete initial VAL')
        lock_selection(dest/'initial_val.json',dict(Mean6=metrics))
    finish(cfg,p,exp,initial,origin,dest,ckpt)


def finish(cfg,p,exp,initial,origin,dest,ckpt,*,arm='T11',base='Mean6',common=avg.COMMON,formal=avg.FORMAL):
    smoke = p['smoke']
    anchor = cfg['stages'][0]['anchor']
    if (dest/'fitted.json').exists():
        fitted = read(dest/'fitted.json')
        if fitted[base]!=origin['sha256']:
            raise ValueError('Changed mean')
    else:
        fitted = recipe.fit(exp,initial,cfg,p,origin,dest,ckpt,base=base)
        gc.collect()
        torch.cuda.empty_cache()
    new,sha = recipe.assemble(exp,ckpt,fitted,arm=arm,base=base)
    models = dict(JR=recipe.live.load(CKPT/'T6.pt','cuda'),JAlign=new)
    case = next(c for c in recipe.jf._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])['train']
                if c['frames']>=256)
    x = recipe.jm.frames(case,0,256)[None].cuda()
    write_json(dest/'mirror.json',recipe.report.jr.mirror(new,exp.model,x))
    if not smoke:
        recipe.plot(dest,fitted,origin)
        if not (dest/'timing.json').exists():
            write_json(dest/'timing.json',names(recipe.report.timing(models,x),arm))
    if not (dest/'val.json').exists():
        evaluate(models,exp.val,anchor,dest,'val',smoke,arm=arm)
    if not smoke:
        lock_selection(dest/'TEST_LOCK.json',{arm:sha,'T6':SOURCE,'fitted':fitted,'decision':file_hash(dest/'decision.json')})
        if not (dest/'test.json').exists():
            evaluate(models,recipe.jo.parent.heldout(cfg,exp),anchor,dest,'test',False,arm=arm)
    mark_done(dest,common if smoke else formal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=avg.safe_name)
    args = parser.parse_args()
    cfg,p,exp,initial,weights = prepare(args.tag,args.action=='smoke',args.action=='plan')
    print(p['source'],flush=True)
    if args.action=='plan':
        return
    dest,ckpt = ROOT/'result'/p['tag'],ROOT/'ckpt'/p['tag']
    ckpt.mkdir(parents=True,exist_ok=True)
    with run_lock(dest):
        if not verify_done(dest):
            run(cfg,p,exp,initial,weights,dest,ckpt)
        elif read(dest/'protocol.json')!=p:
            raise ValueError('Different sealed study')
        if not p['smoke']:
            recipe.archive(dest,avg.FORMAL)


if __name__=='__main__':
    main()
