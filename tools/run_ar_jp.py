"""JP: same pre-JD/JOD joint parent, frozen EF, paired fractional area supervision."""
import argparse
import gc
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_jp as jp, ar_jd as jd
from research_pipeline.ar_natural_seg import NaturalVideos
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_je as je, run_ar_jod as jod, run_ar_jd as prior
from tools.ar_rolling_stats import paired
from tools.run_ar_joint_stream import benchmark, ef_report, eval_rows, experiment, heldout, js, opaque, timed_stream
from tools.run_patch8_stage_a import read, lock_selection
from utils.final_temporal_data import _load_manifest

ROOT = prior.parent.FS/'outputs_ar_jp'
JE = je.ROOT/'result/ar_je_20261217'


def plan(tag,smoke):
    cfg,templates,parent,folder,baseline = je.plan(tag,smoke)
    if not verify_done(JE) or not verify_done(folder):
        raise ValueError('Complete both EF arms and reference before JP')
    ef = read(JE/'protocol.json')
    arm = parent['source']
    base = read(folder/'protocol.json')
    if ef['source']!=arm or ef['sha256']!=parent['sha256']:
        raise ValueError('Changed JE parent')
    if arm=='JD':
        _,_,p,path = prior.plan(tag,smoke)
        if p['source']!=base['source']:
            raise ValueError('Incorrect JS1 source')
    else:
        _,_,p,path = jod.plan(tag,smoke)
        if p['source']!=base['source'] or p['parents']!=base['parents']:
            raise ValueError('Incorrect origin source')
    source = file_hash(path)
    if source!=read(folder/'TEST_LOCK.json')['parent'] or source==file_hash(baseline):
        raise ValueError('Expected original joint parent, not the adapted decoder')
    micro = read(folder/'runtime.json')['micro']
    if micro not in (8,16,32):
        raise ValueError('Unexpected original micro batch')
    protocol = dict(arm='JP',base=arm,base_sha=parent['sha256'],source=source,smoke=smoke,micro=micro,
        manifest=base['manifest'],frozen=base['frozen'],seed=42,
        code=[file_hash(k) for k in (__file__,jp.__file__,jd.__file__,prior.__file__)],
        loss='original Dice + .15 * SmoothL1(beta .03) of fractional area change, TRAIN GT ordered, predicted denominator min32',
        selection='highest full patient VAL Dice, earliest; JD 3 views, AdamW 3e-5 wd .01 batch32 norm1 18 epochs patience5',
        gates='VAL all: g MAE -0.10 pp with patient Dice >= -0.02 pp; or Dice +0.03 pp with g MAE <= +0.05 pp; also J separately')
    return cfg,templates,protocol,path,folder,baseline


def population(rows):
    ef = [r['patient'] for r in rows if r['view']=='ef' and len(r['readings'])>=5]
    seg = {}
    for r in rows:
        if r['view']=='seg':
            seg.setdefault(r['patient'],[]).append(r['source_frame'])
    if len(set(ef))!=len(ef) or any(len(v)!=2 or len(set(v))!=2 for v in seg.values()):
        raise ValueError('Duplicate EF or incomplete mask pair')
    a,b = set(ef),set(seg)
    if len({opaque(k) for k in a|b})!=len(a|b):
        raise ValueError('Case collision')
    return {opaque(k) for k in a&b},dict(ef128=len(a),seg=len(b),both=len(a&b),union=len(a|b),
                                     ef128_only=len(a-b),seg_without_ef128=len(b-a))


def compare(rows,original):
    masks = lambda seq:[r for r in seq if r['view']=='seg']
    raw,stats = prior.paired(masks(original),masks(rows))
    def rename(d):
        return {k.replace('S1','JP').replace('S0','base'):v for k,v in d.items()}
    frames = [rename(r) for r in raw]
    simultaneous,counts = population(rows)
    if (simultaneous,counts)!=population(original):
        raise ValueError('Unmatched population')
    common = [r for r in frames if r['case'] in simultaneous]
    if len(common)!=2*len(simultaneous):
        raise ValueError('Incomplete paired EF/seg population')
    geo = {}
    for group,subset in [('all',frames),('ef128',common)]:
        table = jp.patients(subset)
        geo[group] = jp.summary(table,paired)
    # Also report global and patient-mean Dice on precisely the common subgroup.
    _,matched = prior.paired(*[[r for r in masks(s) if opaque(r['patient']) in simultaneous]
                               for s in (original,rows)])
    geo['ef128']['population'] = counts
    return frames,{**{k:rename(r) for k,r in stats.items()},'ef128':rename(matched['all'])},geo


@torch.no_grad()
def report(net,exp,cfg,protocol,folder,baseline,export,split,dest,best,timing):
    data = exp.val if split=='val' else heldout(cfg,exp)
    jod.jo.load_net(net,baseline)
    if jd.signature(net)!=protocol['frozen']:
        raise ValueError('Wrong frozen reference')
    old = eval_rows(net,data,split+'/'+protocol['base'])
    jod.jo.load_net(net,export)
    if jd.signature(net)!=protocol['frozen']:
        raise ValueError('Wrong frozen export')
    new = eval_rows(net,data,split+'/JP')
    audit = jod.identical(old,new)
    frames,stats,geo = compare(new,old)
    ref = read(folder/(split+'.json'))['metrics']
    metrics = js.reduce(new,cfg['stages'][0]['anchor'])[0]
    if (abs(stats['all']['base']-ref['dice_mean'])>1e-6 or
            abs(stats['all']['JP']-metrics['dice_mean'])>1e-9 or
            abs(ref['instant']-metrics['instant'])>1e-6 or
            geo['all']['n']!=ref['patients'] or geo['ef128']['population']['ef128']!=ref['ef128'] or
            geo['ef128']['n']!=geo['ef128']['population']['both']):
        raise ValueError('Reference drift')
    ef_rows,ef = ef_report(new,split)
    if split=='val':
        if abs(metrics['dice_mean']-best['dice'])>1e-5:
            raise ValueError('VAL selection drift')
        csv_rows(dest/'val_seg.csv',frames)
        csv_rows(dest/'val_ef.csv',[jod.jo.remap(r,'JS1','JP') for r in ef_rows])
        g = geo['all']['metrics']['g_mae_pp']['delta']
        d = stats['all']['delta_pp']
        fast = timing['shared']['all_ms'][0]<timing['two']['all_ms'][0]
        score = float(metrics['joint_score'])
        lock_selection(dest/'decision.json',dict(split='val',J=score,g_delta=g,dice_delta=d,
                                               faster=fast,**jp.gates(g,d,score,fast)))
    else:
        metrics.pop('joint_score')
    write_json(dest/(split+'.json'),dict(base=protocol['base'],metrics=metrics,ef_check=audit,seg=stats,
        ef={k:{m:jod.jo.remap(d,'JS1','JP') if isinstance(d,dict) else d for m,d in r.items()}
            for k,r in ef.items()},geometry=geo,coverage=data.stats(),
        note='g is fractional area change, not EF. GT area order, hard prediction denominator min1 pixel. Rates are fractions.'))
    print(split,metrics,geo['all']['metrics']['g_mae_pp'],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('plan','smoke','run'))
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,protocol,path,folder,baseline = plan(args.tag,smoke)
    print('JP',protocol,flush=True)
    if args.action=='plan':
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(ROOT).free<11*prior.GIB:
            raise OSError('Disk reserve')
        torch.manual_seed(42)
        torch.set_num_threads(2)
        exp = experiment(cfg)
        net = exp.model
        jod.jo.load_net(net,path)
        net.requires_grad_(False)
        data = cfg['data']['seg_recipe']['data']
        manifest = _load_manifest(data['coverage_manifest'])
        if (jd.signature(net)!=protocol['frozen'] or 'test' in manifest or
                file_hash(data['coverage_manifest'])!=protocol['manifest']):
            raise ValueError('Wrong starting point')
        limit = 32 if smoke else None
        tr = [jd.TrainViews(manifest,data['augmentation'],v,limit) for v in range(3)]
        val = NaturalVideos(manifest,'val',42,limit=limit)
        locked = dest/'TEST_LOCK.json'
        if locked.exists():
            # The original run stopped serializing NumPy booleans after locking epoch 5.
            # Only allow this exact prior code pair to resume at evaluation, never training.
            old = read(dest/'protocol.json')
            previous = ['96fec5e29cd87aefcd056092c6ef31d5ee2f9b2fd8ea67643fc821d41279f84e',
                        'e33357a9cdbc8248919300ecf3c349251bc44d6309b4c7916fa01ed14105cb1a']
            if old!=protocol and old!=dict(protocol,code=previous+protocol['code'][2:]):
                raise ValueError('Protocol drift')
            if old!=protocol and (dest/'report_fix.json').exists():
                fix = read(dest/'report_fix.json')
                if (fix['lock']!=file_hash(locked) or fix['original']!=old['code'] or
                        fix['code']!=['84399fb76ec325b820901fd24f0eeaf7c55c51dfd75a7e7c652e318dc51f3d1e']+protocol['code'][1:]):
                    raise ValueError('Changed reporting chain')
                lock_selection(dest/'population_fix.json',dict(code=protocol['code'],preceding=file_hash(dest/'report_fix.json'),
                         change='Auxiliary EF128 subset intersects both masks; no change to primary cohorts'))
            elif old!=protocol:
                lock_selection(dest/'report_fix.json',dict(code=protocol['code'],original=old['code'],
                               lock=file_hash(locked),change='serialize decision flags as native bool'))
        else:
            lock_selection(dest/'protocol.json',protocol)
        i = next(i for i,c in enumerate(val.cases) if c['frames']>=128)
        x = val[i]['video'][None,:128].cuda()
        with torch.no_grad():
            before = timed_stream([net],x,True)[0]
        export = ckpt/'best.pt'
        if (dest/'TEST_LOCK.json').exists():
            best = read(dest/'TEST_LOCK.json')['JP']
            if file_hash(export)!=best['sha256']:
                raise ValueError('Changed locked weights')
            jod.jo.load_net(net,export)
        else:
            if torch.cuda.mem_get_info()[0]<=20*prior.GIB:
                raise MemoryError('Need a dedicated free GPU')
            dev,vi = jod.cache_views(net,[val],'VAL')
            initial = jd.validate(net.seg,dev)
            train,ti = jod.cache_views(net,tr,'TRAIN')
            if not smoke:
                original = read(folder/'cache.json')
                if (original['train']['views']!=ti['views'] or
                        abs(initial['dice']-original['initial']['dice'])>1e-6 or
                        (len(tr[0]),len(val))!=(7460,1288)):
                    raise ValueError('Changed initial decoder or population')
            write_json(dest/'cache.json',dict(train=ti,val=vi,initial=initial,
                       area_counts=[jp.counts(train[1][:,i]) for i in range(3)]))
            best = prior.fit(net,train,dev,dest,ckpt,protocol,parent_hash=protocol['source'],
                             fixed_micro=protocol['micro'],objective=jp.loss)
            del train,dev
            gc.collect()
        if (jd.signature(net)!=protocol['frozen'] or
                any(p.grad is not None for k,p in net.named_parameters() if not k.startswith('seg.'))):
            raise ValueError('Backbone or EF changed')
        net.eval().requires_grad_(False).zero_grad(set_to_none=True)
        names = ['protocol.json','runtime.json','cache.json','metrics.csv','timing.json']
        if (dest/'report_fix.json').exists():
            names.append('report_fix.json')
        if (dest/'population_fix.json').exists():
            names.append('population_fix.json')
        with torch.no_grad():
            if not torch.equal(before,timed_stream([net],x,True)[0]):
                raise ValueError('EF drift')
            if not (dest/'timing.json').exists():
                write_json(dest/'timing.json',benchmark(net,templates,x))
            if not smoke:
                lock_selection(dest/'TEST_LOCK.json',dict(parent=protocol['source'],JP=best,selection='VAL patient Dice'))
                for split in ('val','test'):
                    if not (dest/(split+'.json')).exists():
                        report(net,exp,cfg,protocol,folder,baseline,export,split,dest,best,read(dest/'timing.json'))
                names += ['TEST_LOCK.json','decision.json','val.json','test.json','val_seg.csv','val_ef.csv']
        mark_done(dest,names)


if __name__=='__main__':
    main()
