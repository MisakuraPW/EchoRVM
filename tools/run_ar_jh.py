"""JH: train a single replacement JF correction with within-tubelet detail."""
import argparse
import copy
import gc
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_jh as jh, ar_jm as jm, ar_joint_stream as js
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jf as jf, run_ar_jm as base
from tools.run_patch8_stage_a import read,lock_selection

ROOT = base.je.parent.FS/'outputs_ar_jh'
JM = base.ROOT/'result/ar_jm_20261218'


def plan(tag,smoke):
    cfg,templates,p,_,path = jf.plan(tag,smoke)
    if not verify_done(JM) or not verify_done(base.JF):
        raise ValueError('Unsealed comparator')
    bundle = base.ROOT/'ckpt'/JM.name/'JM.pt'
    lock = read(JM/'TEST_LOCK.json')
    if (file_hash(bundle)!=lock['bundle'] or lock['JOD']!=p['sha256'] or
            lock['JF']!=read(base.JF/'TEST_LOCK.json')['JF']['sha256'] or
            read(base.JF/'cache.json')['small_threshold']!=647):
        raise ValueError('Comparator or threshold mismatch')
    p.update(parent_bundle=lock,seal=file_hash(JM/'DONE.json'),
             code=[file_hash(k) for k in (__file__,jm.__file__,jh.__file__,jf.__file__,jf.jf.__file__,base.__file__)],
             update='889 parameters; one signed half-difference channel, replaces JF. No other trainable params',
             selection='VAL patient Dice earliest max; vs JF >=+.02pp, ED/ES/global >=-.02pp, same EF, <=5% overhead, faster than dual')
    return cfg,templates,p,path,bundle


@torch.no_grad()
def evaluate(net,head,data,anchor,dest,split,best,timing):
    start = time.perf_counter()
    original,updated = [],[]
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        y,z = jm.packed(net,batch,head)
        for k,rows in enumerate((original,updated)):
            rows.extend(js.rows_for(batch,y,z[:,k] if z is not None else None))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(batch),len(data),round(time.perf_counter()-start,1),flush=True)
    ref = base.summary(original,data,anchor,dest,split)
    audit = base.je.jod.identical(updated,original)
    seg = lambda rows:[r for r in rows if r['view']=='seg']
    frames,stats = jf.paired(seg(original),seg(updated))
    for k,subset in [('small_ES',[r for r in frames if r['phase']=='ES' and r['t']<=647]),
                     ('offset0',[r for r in frames if r['f']%2==0]),
                     ('offset1',[r for r in frames if r['f']%2==1])]:
        if subset:
            stats[k] = jf.pair_stats(subset)
    metrics = js.reduce(updated,anchor)[0]
    earlier = read(JM/(split+'.json'))['metrics']
    if abs(ref['metrics']['dice_mean']-earlier['dice_mean'])>1e-7 or abs(metrics['instant']-earlier['instant'])>.0001:
        raise ValueError('JM replay mismatch')
    renamed = lambda row:{k.replace('S0','JF').replace('S1','JH'):v for k,v in row.items()}
    if split=='val':
        if abs(metrics['dice_mean']-best['dice'])>1e-5:
            raise ValueError('Dense VAL disagreement')
        csv_rows(dest/'val_seg.csv',[renamed(row) for row in frames])
        lock_selection(dest/'decision.json',dict(split=split,candidate=jh.accept(stats,timing['128']),
            J=metrics['joint_score'],overhead=timing['128']['JH']['all_ms'][0]/timing['128']['JM']['all_ms'][0]-1,
            small_threshold=647))
    report = dict(metrics=metrics,seg={k:renamed(v) for k,v in stats.items()},ef_shared_output=audit,
                  coverage=data.stats(),small_threshold=647,reference=ref,seconds=time.perf_counter()-start)
    write_json(dest/(split+'.json'),report)
    print(split,stats['all'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,p,path,bundle = plan(args.tag,smoke)
    if args.action=='plan':
        print(p)
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        torch.manual_seed(42)
        torch.set_num_threads(2)
        exp = jf.experiment(cfg)
        # Match JF's exact initialization point, before constructing the deployment mirror.
        jf.je.jod.jo.load_net(exp.model,path)
        exp.model.requires_grad_(False)
        head = jh.PairRefiner().cuda()
        if sum(p.numel() for p in head.parameters())!=889:
            raise ValueError('Changed topology')
        exp.model.cpu()
        net = jm.load(bundle,'cuda')
        data = cfg['data']['seg_recipe']['data']
        p.update(frozen=base.je.signature(net),manifest=file_hash(data['coverage_manifest']))
        if p['manifest']!=read(base.JF/'protocol.json')['manifest']:
            raise ValueError('Wrong data')
        lock_selection(dest/'protocol.json',p)
        lock = dest/'TEST_LOCK.json'
        if lock.exists():
            best = read(lock)['JH']
            if file_hash(ckpt/'best.pt')!=best['sha256']:
                raise ValueError('Changed checkpoint')
            head.load_state_dict(torch.load(ckpt/'best.pt',map_location='cpu',weights_only=False)['model'])
            head.eval().requires_grad_(False)
        else:
            manifest = jf._load_manifest(data['coverage_manifest'])
            if 'test' in manifest:
                raise ValueError('Development only')
            tr = [jf.jd.TrainViews(manifest,data['augmentation'],v,64 if smoke else None) for v in range(3)]
            val = jf.NaturalVideos(manifest,'val',42,limit=64 if smoke else None)
            dev,vi = jf.extract(net,[val],'VAL',with_pair=True)
            initial = jf.jf.validate(head,dev,check=True)
            old = read(base.JF/'cache.json')
            if not smoke and abs(initial['dice']-old['initial']['dice'])>1e-6:
                raise ValueError('Initial replay mismatch')
            train,ti = jf.extract(net,tr,'TRAIN',with_pair=True)
            if not smoke and (ti['views']!=old['train']['views'] or vi['views']!=old['val']['views']):
                raise ValueError('Population changed')
            write_json(dest/'cache.json',dict(initial=initial,train=ti,val=vi,small_threshold=647))
            best = jf.fit(head,train,dev,p,dest,ckpt)
            del dev,train
            gc.collect()
        names = ['protocol.json','cache.json','runtime.json','metrics.csv']
        if not smoke:
            lock_selection(lock,dict(parent=p['parent_bundle'],JH=best,selection='VAL patient Dice'))
            if not (dest/'timing.json').exists():
                video = next(c for c in exp.train.cases if c['frames']>=128)
                x = base.frames(video,0,128)[None].cuda()
                other = copy.deepcopy(net)
                other.refiner = copy.deepcopy(head)
                write_json(dest/'timing.json',base.benchmark(net,templates,x,extra=other))
                del other,x
            for split in ('val','test'):
                if (dest/(split+'.json')).exists():
                    continue
                dataset = exp.val if split=='val' else base.heldout(cfg,exp)
                evaluate(net,head,dataset,cfg['stages'][0]['anchor'],dest,split,best,read(dest/'timing.json'))
            names += ['TEST_LOCK.json','timing.json','val.json','test.json','decision.json','val_seg.csv','val_ef.csv']
        if base.je.signature(net)!=p['frozen'] or any(v.grad is not None for v in net.parameters()):
            raise ValueError('Frozen parameters changed')
        mark_done(dest,names)


if __name__=='__main__':
    main()
