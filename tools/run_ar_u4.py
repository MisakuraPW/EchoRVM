"""U4: a single local spatial alignment on locked P3. No temporal state changes."""
import argparse
import copy
import gc
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from research_pipeline import ar_jm as live, ar_p3 as p3, ar_u4 as u4
from research_pipeline.artifacts import file_hash,mark_done,verify_done,run_lock,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_p3 as base, run_ar_jf as jf, run_ar_t5 as surface
from tools.run_patch8_stage_a import read,lock_selection

ROOT = base.ROOT.with_name('outputs_ar_u4')
PARENT = base.ROOT/'result/ar_p3_20261226_evaluation'
SOURCE = base.ROOT/'ckpt/ar_p3_20261226/P3/P3.pt'
SHA = '6ff54427ebc2b6f68f1b09262f3422623084dd1af851706a0aaf9d32cfee860a'


def rename(d):
    if isinstance(d,dict):
        return {k.replace('JR','P3').replace('JAlign','U4').replace('S0','P3').replace('S1','U4'):rename(v)
                for k,v in d.items()}
    return d


def candidate(stats):
    return stats['all']['delta_pp']>=.05 and min(stats['all']['global_delta_pp'],
        stats['ED']['delta_pp'],stats['ES']['delta_pp'])>=-.02


@torch.no_grad()
def evaluate(net,extra,data,anchor,dest,split,best):
    if split=='test' and read(dest/'TEST_LOCK.json')['val']!=file_hash(dest/'val.json'):
        raise ValueError('Changed selection')
    obs,dist = {'JR':[],'U4':[]},{'JR':{},'U4':{}}
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(len(data),i+8))]
        pred,pair = live.packed(net,batch,extra)
        for k,key in enumerate(obs):
            masks = pair[:,k] if pair is not None else None
            obs[key].extend(p3.js.rows_for(batch,pred,masks))
            surface.surface_rows(batch,masks,key,dist[key],None)
        if i%128==0:
            print(split,i,len(data),flush=True)
    previous = read(PARENT/(split+'.json'))
    stats = {k:p3.js.reduce(rows,anchor)[0] for k,rows in obs.items()}
    if data.stats()!=previous['coverage']:
        raise ValueError('Coverage changed')
    for key in ('instant','dice_mean','dice_global_mean'):
        if stats['JR'][key]!=previous['metrics']['P3'][key]:
            raise ValueError('P3 replay mismatch: '+key)
    if stats['U4']['instant']!=stats['JR']['instant']:
        raise ValueError('Changed EF')
    frames,paired = jf.paired(*([r for r in rows if r['view']=='seg'] for rows in obs.values()))
    distances = surface.surface_stats(frames,dist,'U4')
    result = rename(dict(metrics=stats,coverage=data.stats(),seg=paired,surface_px112=distances,
                         ef='Single shared EF output; unchanged P3 descriptors and readout'))
    if split=='val':
        if abs(best['dice']-stats['U4']['dice_mean'])>1e-5:
            raise ValueError('Cached vs full-stream Dice mismatch')
        csv_rows(dest/'val_seg.csv',[rename(row) for row in frames])
        old = {(r['case'],int(r['end'])):r for r in base.report.jm.table(PARENT/'val_ef.csv')}
        for r in obs['JR']:
            if r['view']=='ef':
                for j,value in enumerate(r['readings']):
                    rec = old.pop((base.report.jm.opaque(r['patient']),64+16*j))
                    if float(rec['P3'])!=value or float(rec['target'])!=float(r['target']):
                        raise ValueError('VAL EF not identical')
        if old:
            raise ValueError('Incomplete VAL reads')
        compare = dict(previous,metrics=dict(previous['metrics'],P3=stats['U4']))
        lock_selection(dest/'decision.json',dict(vs_P3=candidate(paired),vs_T6=base.gate(compare)))
    write_json(dest/(split+'.json'),result)
    print(split,paired['all'])


def run(args):
    smoke = args.action=='smoke'
    if not verify_done(PARENT) or file_hash(SOURCE)!=SHA or read(PARENT/'TEST_LOCK.json')['bundle']!=SHA:
        raise ValueError('Missing locked P3')
    cfg = base.plan(args.tag,smoke)
    tag = cfg['run']['tag']
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    if args.action=='plan':
        print(tag,SHA)
        return
    files = ['protocol.json','cache.json','runtime.json','metrics.csv','mirror.json']
    if not smoke:
        files.extend(['val_seg.csv','val.json','test.json','decision.json','TEST_LOCK.json','timing.json','training.png'])
    with run_lock(dest):
        if not verify_done(dest):
            torch.manual_seed(42)
            torch.set_num_threads(2)
            exp = base.parent.experiment(cfg)
            exp.model.cpu()
            net = p3.load(SOURCE,'cuda')
            model = u4.Warp().cuda()
            data = cfg['data']['seg_recipe']['data']
            protocol = dict(smoke=smoke,sha256=SHA,seed=42,manifest=file_hash(data['coverage_manifest']),
                parent_seal=file_hash(PARENT/'DONE.json'),frozen=jf.je.signature(net),
                code=[file_hash(m) for m in (__file__,u4.__file__,p3.__file__,jf.__file__,jf.jf.__file__,
                      live.__file__,surface.__file__,base.__file__)],
                selection='Max VAL patient Dice, earliest; +.05pp, global/ED/ES >=-.02 pp vs P3',
                training='JF views/schedule; foreground soft Dice + .1 edge BCE, max shift 2px')
            lock_selection(dest/'protocol.json',protocol)
            frozen = dest/'TEST_LOCK.json'
            if frozen.exists():
                best = read(frozen)['best']
                if file_hash(ckpt/'best.pt')!=best['sha256']:
                    raise ValueError('Changed U4 checkpoint')
                model.load_state_dict(torch.load(ckpt/'best.pt',weights_only=False,map_location='cpu')['model'])
                model.eval().requires_grad_(False)
            else:
                manifest = jf._load_manifest(data['coverage_manifest'])
                if 'test' in manifest:
                    raise ValueError('Development only')
                n = 64 if smoke else None
                val = jf.NaturalVideos(manifest,'val',42,limit=n)
                tr = [jf.jd.TrainViews(manifest,data['augmentation'],v,n) for v in range(3)]
                dev,vi = jf.extract(net,[val],'VAL',with_pair=True)
                dev = u4.prepare(dev,net.refiner)
                initial = jf.jf.validate(model,dev,check=True)
                if not smoke and (len(val)!=1288 or len(tr[0])!=7460 or
                        abs(initial['dice']-read(PARENT/'val.json')['metrics']['P3']['dice_mean'])>1e-5):
                    raise ValueError('Population or zero-warp mismatch')
                train,ti = jf.extract(net,tr,'TRAIN',with_pair=True)
                train = u4.prepare(train,net.refiner)
                write_json(dest/'cache.json',dict(initial=initial,train=ti,val=vi,
                    bytes=sum(t.numel()*t.element_size() for cache in (dev,train) for t in cache)))
                best = jf.fit(model,train,dev,protocol,dest,ckpt)
                del train,dev
                gc.collect()
            other = copy.deepcopy(net)
            other.refiner = u4.Refined(other.refiner,model).eval()
            cases = jf._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])['train']
            x = base.report.jm.frames(next(c for c in cases if c['frames']>=256),0,256)[None].cuda()
            with torch.no_grad():
                a,b = live.Live(net),live.Live(other)
                for clip in x.split(16,1):
                    _,y = a.push(clip)
                    _,z = b.push(clip)
                    torch.testing.assert_close(y,z,rtol=0,atol=0)
                write_json(dest/'mirror.json',dict(equal_EF_reads=13,bytes=b.storage()))
            if not smoke:
                if not frozen.exists():
                    write_json(dest/'timing.json',rename(base.report.timing(dict(JR=net,JAlign=other),x)))
                    plot(dest)
                    evaluate(net,other.refiner,exp.val,cfg['stages'][0]['anchor'],dest,'val',best)
                    lock_selection(frozen,dict(best=best,parent=SHA,val=file_hash(dest/'val.json')))
                if not (dest/'test.json').exists():
                    evaluate(net,other.refiner,base.parent.heldout(cfg,exp),cfg['stages'][0]['anchor'],dest,'test',best)
            if jf.je.signature(net)!=protocol['frozen']:
                raise ValueError('Frozen weights changed')
            mark_done(dest,files)
        if not smoke:
            base.ref.recipe.archive(dest,files)


def plot(dest):
    import matplotlib.pyplot as plt
    rows = base.report.jm.table(dest/'metrics.csv')
    fig,axs = plt.subplots(1,2,figsize=(8,3),layout='constrained')
    for ax,k in zip(axs,('train_loss','dice')):
        ax.plot([int(r['epoch']) for r in rows],[float(r[k]) for r in rows])
        ax.set(xlabel='Epoch',ylabel=k)
    fig.savefig(dest/'training.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['plan','smoke','run'])
    cli.add_argument('--tag',required=True,type=safe_name)
    run(cli.parse_args())
