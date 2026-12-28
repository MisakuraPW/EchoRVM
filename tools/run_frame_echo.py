"""One frozen P3 extraction and two independently locked frame exits."""
import argparse
import copy
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from research_pipeline import frame_scale as fs, ar_u4, ar_jm as live
from research_pipeline.artifacts import file_hash,mark_done,verify_done,run_lock,write_json
from research_pipeline.engine import csv_rows
from tools import run_ar_u4 as prior, run_ar_p3 as base, run_ar_jf as jf, run_ar_t5 as surface
from tools.run_patch8_stage_a import read,lock_selection

ROOT = base.ROOT.with_name('outputs_frame_echo')
ARMS = dict(U4=ar_u4.Warp,FScale=fs.EchoScale)


def names(values,arm):
    if not isinstance(values,dict):
        return values
    return {k.replace('JR','P3').replace('S0','P3').replace('S1',arm):names(v,arm)
            for k,v in values.items()}


def load_exit(net,arm,path,sha):
    if file_hash(path)!=sha:
        raise ValueError('Changed exit')
    obj = torch.load(path,map_location='cpu',weights_only=True)
    if obj['source']!=prior.SHA:
        raise ValueError('Wrong P3 parent')
    layer = ARMS[arm]()
    layer.load_state_dict(obj['model'])
    return ar_u4.Refined(net.refiner,layer.to(next(net.parameters()).device)).eval().requires_grad_(False)


def train(net,cfg,dest,ckpt,protocol):
    data = cfg['data']['seg_recipe']['data']
    manifest = jf._load_manifest(data['coverage_manifest'])
    if 'test' in manifest:
        raise ValueError('Expected development data')
    n = 64 if cfg['smoke'] else None
    val = jf.NaturalVideos(manifest,'val',42,limit=n)
    tr = [jf.jd.TrainViews(manifest,data['augmentation'],v,n) for v in range(3)]
    dev,vi = jf.extract(net,[val],'VAL',with_pair=True)
    dev = ar_u4.prepare(dev,net.refiner)
    cache,ti = jf.extract(net,tr,'TRAIN',with_pair=True)
    cache = ar_u4.prepare(cache,net.refiner)
    write_json(dest/'cache.json',dict(train=ti,val=vi,bytes=sum(t.numel()*t.element_size()
               for bank in (dev,cache) for t in bank)))
    locks = {}
    for arm,constructor in ARMS.items():
        torch.manual_seed(42)
        model = constructor().cuda()
        initial = jf.jf.validate(model,dev,check=True)
        if not n and (len(val)!=1288 or len(tr[0])!=7460 or
                abs(initial['dice']-read(prior.PARENT/'val.json')['metrics']['P3']['dice_mean'])>1e-5):
            raise ValueError('Initial validation failed')
        (dest/arm).mkdir(exist_ok=True)
        (ckpt/arm).mkdir(parents=True,exist_ok=True)
        print('Training',arm,initial,flush=True)
        locks[arm] = jf.fit(model,cache,dev,dict(protocol,arm=arm),dest/arm,ckpt/arm)
        prior.plot(dest/arm)
    return locks


@torch.no_grad()
def evaluate(net,heads,data,anchor,dest,split,locks):
    if split=='test':
        frozen = read(dest/'TEST_LOCK.json')
        assert frozen['val']==file_hash(dest/'val.json') and frozen['heads']==locks
    obs = {k:[] for k in ['JR',*heads]}
    dist = {k:{} for k in obs}
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(len(data),i+8))]
        pred,pair = live.packed(net,batch,tuple(heads.values()))
        for k,key in enumerate(obs):
            masks = pair[:,k] if pair is not None else None
            obs[key].extend(base.p3.js.rows_for(batch,pred,masks))
            surface.surface_rows(batch,masks,key,dist[key],None)
        if i%128==0:
            print(split,i,len(data),flush=True)
    previous = read(prior.PARENT/(split+'.json'))
    stats = {k:base.p3.js.reduce(rows,anchor)[0] for k,rows in obs.items()}
    assert data.stats()==previous['coverage']
    for key in ('instant','dice_mean','dice_global_mean'):
        assert stats['JR'][key]==previous['metrics']['P3'][key],key
    if split=='val':
        old = {(r['case'],int(r['end'])):r for r in base.report.jm.table(prior.PARENT/'val_ef.csv')}
        for r in obs['JR']:
            if r['view']=='ef':
                for j,value in enumerate(r['readings']):
                    rec = old.pop((base.report.jm.opaque(r['patient']),64+16*j))
                    assert float(rec['P3'])==value and float(rec['target'])==float(r['target'])
        assert not old
    result = dict(metrics={('P3' if k=='JR' else k):v for k,v in stats.items()},coverage=data.stats(),arms={})
    decisions = {}
    for arm in heads:
        a,b = [[r for r in obs[k] if r['view']=='ef'] for k in ('JR',arm)]
        assert all(x['patient']==y['patient'] and list(x['readings'])==list(y['readings'])
                   for x,y in zip(a,b,strict=True))
        frames,paired = jf.paired(*([r for r in obs[k] if r['view']=='seg'] for k in ('JR',arm)))
        distances = surface.surface_stats(frames,dist,arm)
        result['arms'][arm] = names(dict(seg=paired,surface_px112=distances,
                                         identical_ef=sum(len(r['readings']) for r in a)),arm)
        if split=='val':
            assert abs(locks[arm]['dice']-stats[arm]['dice_mean'])<=1e-5
            csv_rows(dest/arm/'val_seg.csv',[names(row,arm) for row in frames])
            compare = dict(previous,metrics=dict(previous['metrics'],P3=stats[arm]))
            gate = base.gate(compare)
            gate['eligible'] = bool(gate['eligible'])
            decisions[arm] = dict(vs_P3=bool(prior.candidate(paired)),vs_T6=gate)
        print(arm,split,paired['all'])
    if split=='val':
        lock_selection(dest/'decision.json',decisions)
    write_json(dest/(split+'.json'),result)


def run(args):
    if not verify_done(prior.PARENT) or file_hash(prior.SOURCE)!=prior.SHA or read(prior.PARENT/'TEST_LOCK.json')['bundle']!=prior.SHA:
        raise ValueError('Missing locked P3')
    smoke = args.action=='smoke'
    cfg = base.plan(args.tag,smoke)
    if args.action=='plan':
        print(prior.SHA,list(ARMS))
        return
    tag = cfg['run']['tag']
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    files = ['protocol.json','cache.json','mirror.json','selection.json']
    for arm in ARMS:
        files.extend(arm+'/'+k for k in ['training.png','metrics.csv','runtime.json'])
    if not smoke:
        files += ['timing.json','val.json','decision.json','TEST_LOCK.json','test.json',*[k+'/val_seg.csv' for k in ARMS]]
    with run_lock(dest):
        if not verify_done(dest):
            torch.manual_seed(42)
            torch.set_num_threads(2)
            exp = base.parent.experiment(cfg)
            exp.model.cpu()
            net = base.p3.load(prior.SOURCE,'cuda')
            protocol = dict(smoke=smoke,sha256=prior.SHA,seed=42,frozen=jf.je.signature(net),
                parent=file_hash(prior.PARENT/'DONE.json'),data=file_hash(cfg['data']['seg_recipe']['data']['coverage_manifest']),
                code=[file_hash(f) for f in (__file__,prior.__file__,ar_u4.__file__,fs.__file__,jf.__file__,
                     jf.jf.__file__,live.__file__,surface.__file__,base.__file__)],
                lr=dict(U4=.001,FScale=.0003),loss='foreground Dice + .1 weighted BCE',
                selection='max VAL patient Dice, earliest; +.05 pp, global/ED/ES >=-.02 vs P3')
            # Only the pre-serialization-fix run may resume from already locked exits.
            original = 'f78aad1a969f413d78ccf6067bb344c9e3f54b42df989116d54b97595979fd7e'
            if (not smoke and (dest/'selection.json').is_file()
                    and read(dest/'protocol.json')['code'][0]==original):
                previous = dict(protocol,code=[original,*protocol['code'][1:]])
                lock_selection(dest/'protocol.json',previous)
                lock_selection(dest/'evaluation_code.json',dict(training=original,
                    evaluation=protocol['code'][0],selection=file_hash(dest/'selection.json'),
                    change='convert decision booleans to JSON-native bool'))
                files.append('evaluation_code.json')
            else:
                lock_selection(dest/'protocol.json',protocol)
            if not (dest/'selection.json').exists():
                lock_selection(dest/'selection.json',train(net,cfg,dest,ckpt,protocol))
            locks = read(dest/'selection.json')
            heads = {k:load_exit(net,k,ckpt/k/'best.pt',locks[k]['sha256']) for k in ARMS}
            cases = jf._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])['train']
            x = base.report.jm.frames(next(c for c in cases if c['frames']>=256),0,256)[None].cuda()
            proof,timing = {},{}
            for arm,exit_layer in heads.items():
                other = copy.copy(net)
                other._modules = net._modules.copy()
                other.refiner = exit_layer
                a,b = live.Live(net),live.Live(other)
                for clip in x.split(16,1):
                    _,y = a.push(clip)
                    _,z = b.push(clip)
                    torch.testing.assert_close(y,z,rtol=0,atol=0)
                assert b.storage()==7940
                assert b.flush(x[:,:13])[1] is None
                proof[arm] = dict(equal_reads=13,bytes=7940,params=sum(p.numel() for p in exit_layer.warp.parameters()))
                if not smoke and not (dest/'timing.json').exists():
                    times = base.report.timing(dict(JR=net,JAlign=other),x)
                    timing[arm] = {n:{'P3':v['JR'],arm:v['JAlign']} for n,v in times.items()}
            write_json(dest/'mirror.json',proof)
            if not smoke:
                if timing:
                    write_json(dest/'timing.json',timing)
                anchor = cfg['stages'][0]['anchor']
                if not (dest/'val.json').exists():
                    evaluate(net,heads,exp.val,anchor,dest,'val',locks)
                lock_selection(dest/'TEST_LOCK.json',dict(heads=locks,parent=prior.SHA,val=file_hash(dest/'val.json')))
                if not (dest/'test.json').exists():
                    evaluate(net,heads,base.parent.heldout(cfg,exp),anchor,dest,'test',locks)
            assert jf.je.signature(net)==protocol['frozen']
            mark_done(dest,files)
        if not smoke:
            base.ref.recipe.archive(dest,files)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['plan','smoke','run'])
    cli.add_argument('--tag',required=True,type=prior.safe_name)
    run(cli.parse_args())
