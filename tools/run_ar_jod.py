"""JOD: apply the unchanged JD decoder-only recipe to one VAL-selected capture-origin parent."""
import argparse
import gc
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_jd as jd, ar_joint_stream as js
from research_pipeline.ar_natural_seg import NaturalVideos
from research_pipeline.artifacts import file_hash, write_json, run_lock, mark_done, verify_done
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jd as prior, run_ar_jo as jo, run_ar_jo2 as cycle
from tools.run_ar_natural_seg import paired
from tools.run_patch8_stage_a import read, lock_selection
from utils.final_temporal_data import _load_manifest

ROOT = jo.parent.FS/'outputs_ar_jod'
CYCLE = 'ar_jo2_20261217'
REF = prior.ROOT/'result/ar_jd_20261217'
PARENTS = dict(JO=cycle.ORIGINAL/'joint_stream',JO2=cycle.ROOT/'result'/CYCLE)


def choose(candidates,anchor,js1):
    valid = [name for name in ('JO','JO2') if candidates[name]['M']<=anchor['instant']+.05
             and candidates[name]['shared_ms']<candidates[name]['two_ms']]
    if not valid:
        return None
    pick = min(valid,key=lambda name:candidates[name]['J'])
    if candidates[pick]['J']>js1['joint_score'] and candidates[pick]['M']>=js1['instant']:
        return None
    return pick


def scores(folder,anchor):
    stamps = read(folder/'DONE.json')
    for name in ('timing.json','val.json','TEST_LOCK.json','decision.json'):
        if file_hash(folder/name)!=stamps[name]:
            raise ValueError(f'Broken {name} seal')
    metrics = read(folder/'val.json')['metrics']
    timing = read(folder/'timing.json')
    j = js.score(metrics['instant'],metrics['dice_mean'],anchor)
    if ((metrics['ef128'],metrics['patients'],metrics['source_frames'])!=(1131,1288,2576)
            or abs(read(folder/'decision.json')['J']-j)>1e-8
            or abs(metrics['joint_score']-j)>1e-8):
        raise ValueError('Unmatched JO selection protocol')
    return dict(M=metrics['instant'],D=metrics['dice_mean'],J=j,
                shared_ms=timing['shared']['all_ms'][0],two_ms=timing['two']['all_ms'][0],
                val_sha=stamps['val.json'],timing_sha=stamps['timing.json'])


def plan(tag,smoke):
    cfg,templates = jo.parent.plan(tag,smoke)
    anchor = cfg['stages'][0]['anchor']
    choices = {k:scores(folder,anchor) for k,folder in PARENTS.items()}
    source = choose(choices,anchor,read(prior.SOURCE/'val.json')['metrics'])
    summary,original,pair = cycle.sources()
    lock = read(PARENTS['JO2']/'TEST_LOCK.json')
    if (not pair or lock['pair']!=list(pair) or file_hash(original)!=lock['JO']
            or read(PARENTS['JO']/'TEST_LOCK.json')['anchor']!=anchor):
        raise ValueError('Wrong original source or cycle')
    mean = cycle.ROOT/'ckpt'/CYCLE/'mean.pt'
    if file_hash(mean)!=lock['JO2']:
        raise ValueError('Wrong JO2 weight')
    protocol = dict(source=source,options=choices,parents=lock,anchor=anchor,smoke=smoke,
            code=[file_hash(p) for p in (__file__,prior.__file__,jd.__file__,jo.__file__,cycle.__file__)],
            selection='s0 VAL only: M<=B1+.05 and faster, min J, JO wins tie; JS1 guard',
            training='JD three views, seed42, 32 cases, decoder AdamW 3e-5 wd .01 norm1, 18 epochs patience 5',
            lock='earliest maximum VAL patient Dice, clinical timing and s7 excluded',
            gate='s0 VAL better patient Dice than parent, J<=1, faster, exact EF')
    return cfg,templates,protocol,(original if source=='JO' else mean)


def verify_parent(net,path,protocol):
    summary,original,pair = cycle.sources()
    expected,metadata = cycle.averaged(net,summary,original,pair)
    payload = torch.load(cycle.ROOT/'ckpt'/CYCLE/'mean.pt',map_location='cpu',weights_only=False)
    if not cycle.tensors_equal(expected,payload['model']) or payload['provenance']!=metadata:
        raise ValueError('JO2 does not reproduce the original trajectory mean')
    if file_hash(path)!=protocol['parents'][protocol['source']]:
        raise ValueError('Selected parent SHA mismatch')
    jo.load_net(net,path)
    return metadata


def identical(left,right):
    a,b = [jo.row_map(rows,'ef') for rows in (left,right)]
    if a!=b:
        raise ValueError('EF target or prediction drift on one or more reads')
    return dict(n=len(a),readings=sum(len(r['readings']) for r in a.values()),bitwise_equal=True)


def relabel(value,first,second):
    if not isinstance(value,dict):
        return value
    return {k.replace('JO',first).replace('JS1',second):relabel(v,first,second)
            for k,v in value.items()}


def both_origins(net,data,path,export,split):
    native,offset = {},{}
    shifted = jo.jo.OffsetSeven(data)
    for name,weight in [('parent',path),('JOD',export)]:
        jo.load_net(net,weight)
        native[name] = jo.parent.eval_rows(net,data,split+'/0/'+name)
        offset[name] = jo.parent.eval_rows(net,shifted,split+'/7/'+name)
    # Adapt the two input slots of JO's existing paired bootstrap, not the models.
    slots = lambda x:dict(JO=x['JOD'],JS1=x['parent'])
    sensitivity = relabel(jo.offset_report(slots(native),slots(offset),data.stats()),'JOD','parent')
    return native,sensitivity,dict(s0=identical(*native.values()),s7=identical(*offset.values()))


def accept(score,dice,parent_dice,timing):
    return bool(score<=1 and dice>parent_dice and timing['shared']['all_ms'][0]<timing['two']['all_ms'][0])


@torch.no_grad()
def endpoints(net,path,exp,cfg,templates,x,before,dest,export,protocol,best):
    net.eval().requires_grad_(False).zero_grad(set_to_none=True)
    if not torch.equal(before,jo.parent.timed_stream([net],x,True)[0]):
        raise ValueError('First five EF readings changed')
    if not (dest/'timing.json').exists():
        write_json(dest/'timing.json',jo.parent.benchmark(net,templates,x))
    timing = read(dest/'timing.json')
    if protocol['smoke']:
        return
    lock_selection(dest/'TEST_LOCK.json',dict(parent=file_hash(path),JOD=best,
                   source=protocol['source'],selection='VAL patient Dice'))
    selected = protocol['source']
    for split in ('val','test'):
        if (dest/(split+'.json')).exists():
            continue
        data = exp.val if split=='val' else jo.parent.heldout(cfg,exp)
        native,sensitivity,audit = both_origins(net,data,path,export,split)
        previous = read(PARENTS[selected]/(split+'.json'))
        old_offset = (previous['sensitivity'] if selected=='JO2' else
                      read(cycle.ORIGINAL/'sensitivity'/(split+'.json')))
        for task in ('ef','seg'):
            if old_offset[task+'_n']!=sensitivity[task+'_n']:
                raise ValueError('Changed paired offset population')
            for key,r in sensitivity[task]['metrics'].items():
                if abs(r['parent']-old_offset[task]['metrics'][key][selected])>1e-6:
                    raise ValueError('s7 reference drift')
        new = native['JOD']
        parent_metrics = previous['metrics']
        metrics = js.reduce(new,protocol['anchor'])[0]
        seg = lambda k:[r for r in native[k] if r['view']=='seg']
        rows,stats = paired(seg('parent'),seg('JOD'))
        if (abs(stats['all']['S0']-parent_metrics['dice_mean'])>1e-6 or
                abs(metrics['instant']-parent_metrics['instant'])>1e-6):
            raise ValueError('Natural reference drift')
        rename = lambda d:jo.remap(jo.remap(d,'S0','parent'),'S1','JOD')
        ef_rows,ef = jo.parent.ef_report(new,split)
        if split=='val':
            if abs(metrics['dice_mean']-best['dice'])>1e-5:
                raise ValueError('Dense vs cached validation drift')
            csv_rows(dest/'val_seg.csv',[rename(r) for r in rows])
            csv_rows(dest/'val_ef.csv',[jo.remap(r,'JS1','JOD') for r in ef_rows])
            score = float(metrics['joint_score'])
            lock_selection(dest/'decision.json',dict(split='val',J=score,
                candidate=accept(score,metrics['dice_mean'],parent_metrics['dice_mean'],timing)))
        else:
            metrics.pop('joint_score')
        extra = read(REF/(split+'.json'))['metrics']
        s0 = read(prior.SOURCE/(split+'.json'))['seg']['all']
        print(split,metrics,flush=True)
        write_json(dest/(split+'.json'),dict(source=selected,metrics=metrics,parent=parent_metrics,
            ef_check=audit,seg_pair={k:rename(v) for k,v in stats.items()},coverage=data.stats(),
            ef={k:{m:jo.remap(d,'JS1','JOD') if isinstance(d,dict) else d for m,d in r.items()}
                for k,r in ef.items()},sensitivity=sensitivity,JD_reference=extra,
            S0_reference=dict(patient=s0['reference'],global_dice=s0['global_reference'])))


def cache_views(net,views,name):
    return prior.extract(net,views,device=str(next(net.parameters()).device),name=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,protocol,path = plan(args.tag,smoke)
    print('JOD parent',protocol['source'],protocol['options'],flush=True)
    if args.action=='plan' or not protocol['source']:
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(ROOT).free<11*prior.GIB:
            raise OSError('Insufficient reserve')
        torch.manual_seed(42)
        torch.set_num_threads(2)
        exp = jo.parent.experiment(cfg)
        net = exp.model
        protocol['cycle'] = verify_parent(net,path,protocol)
        net.requires_grad_(False).eval()
        data = cfg['data']['seg_recipe']['data']
        manifest = _load_manifest(data['coverage_manifest'])
        limit = 32 if smoke else None
        tr = [jd.TrainViews(manifest,data['augmentation'],v,limit) for v in range(3)]
        val = NaturalVideos(manifest,'val',42,limit=limit)
        protocol.update(frozen=jd.signature(net),manifest=file_hash(data['coverage_manifest']))
        if ('test' in manifest or protocol['manifest']!=read(REF/'protocol.json')['manifest']
                or (not smoke and (len(tr[0]),len(val))!=(7460,1288))):
            raise ValueError('Not the same TRAIN/VAL cohort as JD')
        lock_selection(dest/'protocol.json',protocol)
        i = next(i for i,c in enumerate(val.cases) if c['frames']>=128)
        x = val[i]['video'][None,:128].cuda()
        with torch.no_grad():
            before = jo.parent.timed_stream([net],x,True)[0]
        export = ckpt/'best.pt'
        if (dest/'TEST_LOCK.json').exists():
            best = read(dest/'TEST_LOCK.json')['JOD']
            if file_hash(export)!=best['sha256']:
                raise ValueError('Sealed model changed')
            jo.load_net(net,export)
        else:
            if torch.cuda.mem_get_info()[0]<=20*prior.GIB:
                raise MemoryError('Need >20 GiB free on this dedicated GPU for JD caches and decoder')
            dev,dev_info = cache_views(net,[val],'VAL')
            initial = jd.validate(net.seg,dev)
            if not smoke and abs(initial['dice']-protocol['options'][protocol['source']]['D'])>1e-5:
                raise ValueError('Parent VAL replay drift')
            train,train_info = cache_views(net,tr,'TRAIN')
            if not smoke and train_info['views']!=read(REF/'cache.json')['train']['views']:
                raise ValueError('Views changed')
            write_json(dest/'cache.json',dict(train=train_info,val=dev_info,initial=initial))
            best = prior.fit(net,train,dev,dest,ckpt,protocol,parent_hash=file_hash(path))
            del train,dev
            gc.collect()
        if (jd.signature(net)!=protocol['frozen'] or
                any(p.grad is not None for k,p in net.named_parameters() if not k.startswith('seg.'))):
            raise ValueError('Frozen weights or gradients changed')
        endpoints(net,path,exp,cfg,templates,x,before,dest,export,protocol,best)
        names = ['protocol.json','runtime.json','timing.json','cache.json','metrics.csv']
        if not smoke:
            names += ['TEST_LOCK.json','decision.json','val.json','test.json','val_seg.csv','val_ef.csv']
        mark_done(dest,names)


if __name__=='__main__':
    main()
