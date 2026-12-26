"""T6: one patch-origin TRAIN intervention, then reproduce the full JR training recipe."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_t6 as t6, ar_jd as jd, ar_jm as live
from research_pipeline.artifacts import layout, file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name, validate
from research_pipeline.cli import execute
from research_pipeline.engine import csv_rows
from tools import run_ar_jo2 as cycle, run_ar_jo as jo, run_ar_jd as decoder
from tools import run_ar_jalign as report, run_ar_jm as jm, run_ar_je as je, run_ar_jf as jf
from tools.run_patch8_stage_a import read, lock_selection
from tools.run_ar_t1 import archive
from utils.checkpoint import atomic_torch_save

ROOT = jo.parent.FS/'outputs_ar_t6'
COMMON = ['protocol.json','JO.csv','JO2.json','features.json','JOD/metrics.csv','JOD/runtime.json',
          'JA.csv','JF/metrics.csv','JF/runtime.json','mirror.json','val.json','fitted.json']
FORMAL = COMMON + ['training.png','TEST_LOCK.json','decision.json','timing.json','test.json',
                   'val_ef.csv','val_seg.csv']


def plan(tag, smoke):
    cfg, _ = jo.plan(tag, smoke)
    # Only the final composition is a submitted model. Keep engine records separate from its seal.
    cfg['run']['root'] = str(ROOT.with_name('outputs_ar_t6_joint'))
    cfg['adapter'] = 'research_pipeline.ar_t6:build'
    epochs = 2 if smoke else 8
    cfg['training'].update(epochs=epochs, patience=None, save_epochs=list(range(1,epochs+1)))
    if (file_hash(report.SOURCE)!=report.align.SOURCE or not verify_done(report.BASE)
            or read(report.BASE/'TEST_LOCK.json')['JR']!=report.align.SOURCE):
        raise ValueError('Unsealed reference JR')
    p = dict(tag=cfg['run']['tag'], smoke=smoke, source=jo.jo.js.OLD, JR=report.align.SOURCE,
             rule='TRAIN JO only, after A4, independent patient/epoch patch8 shifts. Zero if any label clipped. '
                  'No TTA. Same order and windows as JO. 8 epochs; best natural J and fixed cycle mate. '
                  'Then JOD decoder, JA full-mass EF and JF real frames. One final model, not separate arms.',
             gate='VAL only: min EF delta <= -.03 with max <=.01 and both Dice >=-.03, or patient Dice '
                  '>=.03 with global/ED/ES >=-.02 and max EF delta <=.02. First/high <=.05, low <=.10 pp.',
             code=[file_hash(f) for f in (__file__, t6.__file__, jo.__file__, cycle.__file__,
                   decoder.__file__, jd.__file__, je.__file__, jf.__file__, jm.__file__, report.__file__)])
    return validate(cfg), p


def joint(cfg, p, dest, ckpt, *, check_exposure=t6.verify_exposure, base='JO2'):
    if not verify_done(layout(cfg,'JO')['result']):
        if shutil.disk_usage(ROOT).free < 14*2**30:
            raise OSError('Need 14 GiB free before starting the joint stage')
        execute(cfg, only=['JO'])
    d, summary, best, _ = jo.parent.locked_checkpoint(Path(cfg['run']['root']),p['tag'],'JO')
    rows = jm.table(d/'metrics.csv')
    e = int(min(rows, key=lambda r:float(r['val_joint_score']))['epoch'])
    if (e!=summary['selected_epoch'] or len(rows)!=cfg['training']['epochs'] or summary['smoke']!=p['smoke']
            or summary['synthetic'] or summary['epoch']!=len(rows)):
        raise ValueError('Joint selection mismatch')
    if not p['smoke']:
        check_exposure(rows, jm.table(cycle.ORIGINAL/'JO/metrics.csv'))
    csv_rows(dest/'JO.csv', rows)
    torch.manual_seed(42)
    exp = jo.parent.experiment(cfg)
    torch.set_num_threads(2)
    initial = jf.jf.Refiner()
    weights, meta = cycle.averaged(exp.model, summary, best, cycle.neighbors(e, len(rows)))
    exp.model.load_state_dict(weights, strict=True)
    exp.model.requires_grad_(False).eval()
    path = ckpt/'mean.pt'
    if not path.exists():
        atomic_torch_save(dict(model=weights, provenance=meta), path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if not cycle.tensors_equal(weights,saved['model']) or saved['provenance']!=meta:
        raise ValueError('Unexpected cycle mean')
    origin = dict(meta, sha256=file_hash(path), input=p['source'], train_s=summary['completed_train_seconds'],
                  val_s=summary['completed_validation_seconds'], identity=summary['protocol_sha256'])
    lock_selection(dest/(base+'.json'),origin)
    return exp, initial, origin


@torch.no_grad()
def collect(net, datasets, cases, cap, name, *, device='cuda', workers=2):
    """Share clean EF prefixes with segmentation and reuse the two targets across JOD/JF."""
    train = name=='TRAIN'
    n, v = len(datasets[0]), len(datasets)
    detail = getattr(net, 'pair_detail', None)
    tokens = torch.empty(n,v,2,196,448 if detail is not None else 384)
    masks = torch.empty(n,v,2,112,112,dtype=torch.uint8)
    gray = torch.empty(n,v,2,112,112)
    lengths = [min(c['frames'],cap)//16 for c in cases]
    where = {c['patient']:i for i,c in enumerate(cases)}
    desc = torch.zeros(len(cases), 2 if train else 1, max(lengths,default=0), 16, 384)
    hits = [0]*len(cases)
    start = time.perf_counter()
    coverage = []
    clean = datasets[0]
    if train:
        # View zero originally stops at the final supervised clip. Extend only for real EF needs.
        for i,c in enumerate(clean.cases):
            if c['patient'] in where:
                s, ts, real, pad = clean.windows[i]
                end = lengths[where[c['patient']]]*16
                if real<end:
                    clean.windows[i] = (s,ts,end,0)
    for j, ds in enumerate(datasets):
        if ds.records!=clean.records:
            raise ValueError('Case order changed')
        loader = torch.utils.data.DataLoader(ds, batch_size=12, num_workers=workers,
                                             prefetch_factor=1 if workers else None,
                                             collate_fn=decoder.identity)
        offset = clips = shifted = 0
        translations = []
        for batch in loader:
            stop = offset+len(batch)
            targets = torch.stack([s['mask'] for s in batch])
            if targets.min()<0 or targets.max()>1:
                raise ValueError('Expected binary labels')
            masks[offset:stop,j].copy_(targets)
            gray[offset:stop,j].copy_(jf.jf.targets(batch,'cpu').view(len(batch),2,112,112))
            state = None
            order = sorted(range(len(batch)),key=lambda i:-len(batch[i]['video']))
            assigned = 0
            for t in range(0,len(batch[order[0]]['video']),16):
                active = [i for i in order if len(batch[i]['video'])>t]
                x = torch.stack([batch[i]['video'][t:t+16] for i in active]).to(device)
                opts = {}
                if getattr(net.backbone,'dynamics',None) in ('assoc','regional','weighted'):
                    from models.local_association import tail_options
                    opts = tail_options(net.backbone,[batch[i]['nframes']-t for i in active],device)
                result = net.backbone.stream_clip(x,None if state is None else state[:len(active)],**opts)
                state = result['final_state']
                if detail is not None:
                    d,h = detail(x,result['features'],result['frame_outputs'].mean(2),
                                 [batch[i]['nframes']-t for i in active])
                    pooled = d.cpu() if j==0 and cases else None
                else:
                    pooled = result['frame_outputs'].mean(2).cpu() if j==0 and cases else None
                for b,i in enumerate(active):
                    sample = batch[i]
                    ix = where.get(sample['patient'])
                    if j==0 and ix is not None and t//16<lengths[ix]:
                        if t+16>sample['nframes'] or hits[ix]!=t//16:
                            raise ValueError('Padded or missing EF descriptor')
                        desc[ix,0,t//16] = pooled[b]
                        hits[ix] += 1
                    for a,f in enumerate(sample['targets']):
                        if t<=f<t+16:
                            u = result['features'][b,(f-t)//2]
                            if detail is not None:
                                delta = detail.mask(h[b,(f-t)//2])
                                u = torch.cat((u,delta if f%2 else -delta),-1)
                            tokens[offset+i,j,a].copy_(u)
                            assigned += 1
            if assigned!=len(batch)*2:
                raise ValueError('Missing real targets')
            clips += sum(len(s['video'])//16 for s in batch)
            shifted += sum(s.get('source_start',0)>0 for s in batch)
            translations.extend((s['spatial'],s['fallback']) for s in batch if 'spatial' in s)
            offset = stop
            if stop%480==0 or stop==n:
                elapsed = time.perf_counter()-start
                print(name,j,stop,n,round(elapsed,1),'s ETA',round(elapsed*(n*v/(n*j+stop)-1)),flush=True)
        if offset!=n:
            raise ValueError('Incomplete feature cache')
        coverage.append(dict(cases=n,targets=2*n,shifted=shifted,clips=clips))
        if translations:
            if len(translations)!=n:
                raise ValueError('Missing translation record')
            hist = [0]*64
            for (dy,dx),_ in translations:
                hist[8*(dy%8)+dx%8] += 1
            coverage[-1].update(spatial_applied=n-hist[0],spatial_fallback=sum(b for _,b in translations),
                                spatial_hist_yx=hist)
    # A few EF cases have no segmentation label. Never require an intersection.
    missing = [i for i,k in enumerate(hits) if not k]
    for i in missing:
        x = je.Prefix([cases[i]],cap)[0][None].to(device)
        desc[i,0,:lengths[i]] = je.encode(net,x)[0].cpu()
        hits[i] = lengths[i]
    if hits!=lengths or len(where)!=len(cases):
        raise ValueError('Incomplete EF cohort')
    ef = dict(tokens=desc,lengths=lengths,target=torch.tensor([float(c['ef']) for c in cases],device=device))
    info = dict(views=coverage, seconds=time.perf_counter()-start, ef_only=len(missing),
                ef=len(cases), reads=sum(t-3 for t in lengths),
                cache_bytes=sum(x.element_size()*x.numel() for x in (tokens,gray,masks,desc)))
    return (tokens,masks), gray, ef, info


@torch.no_grad()
def coarse(net, cache, gray):
    tokens, masks = cache
    margins = torch.empty_like(gray)
    for x,y in zip(tokens.flatten(0,2).split(64),margins.flatten(0,2).split(64),strict=True):
        z = jd.decode_cached(net.seg,x.cuda())
        y.copy_(z[:,1]-z[:,0])
    if not torch.isfinite(margins).all():
        raise ValueError('Invalid JF margins')
    return tuple(a.cuda() for a in (gray,margins,masks))


def fit(exp, initial, cfg, p, origin, dest, ckpt, *, base='JO2'):
    net = exp.model
    data = cfg['data']['seg_recipe']['data']
    em = jf._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])
    sm = jf._load_manifest(data['coverage_manifest'])
    if 'test' in em or 'test' in sm:
        raise ValueError('Development sets only')
    train, val = [em[k][:(32 if p['smoke'] else None)] for k in ('train','val')]
    limit = 64 if p['smoke'] else None
    views = [jd.TrainViews(sm,data['augmentation'],j,limit) for j in range(3)]
    natural = jf.NaturalVideos(sm,'val',42,limit=limit)
    aug, per_frame, _ = je.build_echo_augment_config(data['augmentation'],112)
    if per_frame or (not p['smoke'] and (len(train),len(val),len(views[0]),len(natural))!=(7427,1279,7460,1288)):
        raise ValueError('Mismatched training or validation population')
    from tools.run_ar_t5 import room
    if not p['smoke'] and room()<36*2**30:
        raise MemoryError('Need 36 GiB of available host memory for RAM-only feature caches')
    tr_cfg = dict(p, origin=origin, frozen=jd.signature(net), initial=je.signature(initial))
    validation, gray_val, va, vi = collect(net,[natural],val,128,'VAL')
    cache, gray, tr, ti = collect(net,views,train,192,'TRAIN')
    if not p['smoke']:
        old = read(jm.JF/'cache.json')
        for new, prior in zip(ti['views'], old['train']['views'],strict=True):
            if new['shifted']!=prior['shifted'] or new['targets']!=prior['targets']:
                raise ValueError('Changed JOD views')
        if (ti['reads']!=read(jf.jx.jp.JE/'baseline.json')['train']['reads'] or vi['ef']!=1279):
            raise ValueError('JA exposure changed')
    replay = jd.validate(net.seg,validation)
    chosen = decoder.fit(net,cache,validation,dest/'JOD',ckpt/'JOD',tr_cfg,parent_hash=origin['sha256'])
    net.eval().requires_grad_(False)
    if jd.signature(net)!=tr_cfg['frozen']:
        raise ValueError('JOD changed encoder or EF weights')
    train_jf = coarse(net,cache,gray)
    val_jf = coarse(net,validation,gray_val)
    del cache, validation, gray, gray_val
    gc.collect()
    tr_cfg.update(sha256=chosen['sha256'],frozen_jod=je.signature(net))
    if abs(jf.jf.validate(initial.cuda(),val_jf,check=True)['dice']-chosen['dice'])>1e-5:
        raise ValueError('Fresh JF does not reproduce JOD')
    ref = initial
    refiner = jf.fit(ref,train_jf,val_jf,tr_cfg,dest/'JF',ckpt/'JF')
    del train_jf,val_jf
    torch.cuda.empty_cache()
    # This is JA's separate augmentation seed, not the two JOD A4 views.
    data_aug = je.Prefix(train,192,aug)
    runtime = je.tune(net,data_aug)
    alt = je.extract(net,[data_aug],runtime,'JA-A4')
    if alt['lengths']!=tr['lengths'] or not torch.equal(tr['target'],alt['target']):
        raise ValueError('Unmatched EF examples')
    tr['tokens'][:,1].copy_(alt['tokens'][:,0])
    write_json(dest/'features.json',dict(train=ti,val=vi,extra=alt['info'],runtime=runtime,**{base.lower()+'_seg':replay},
                                         initial_jf=tr_cfg['initial'],frozen=tr_cfg['frozen_jod']))
    del alt
    _, ef = je.fit(net,tr,va,'JA',dest,ckpt,tr_cfg)
    if je.signature(net)!=tr_cfg['frozen_jod']:
        raise ValueError('JOD changed during readout training')
    fitted = {base:origin['sha256'], 'JOD':chosen, 'JA':ef, 'JF':refiner}
    lock_selection(dest/'fitted.json', fitted)
    return fitted


def assemble(exp, ckpt, fitted, *, arm='T6', base='JO2'):
    net = exp.model
    for k, path in [('JOD',ckpt/'JOD/best.pt'),('JF',ckpt/'JF/best.pt'),('JA',ckpt/'JA.pt')]:
        if file_hash(path)!=fitted[k]['sha256']:
            raise ValueError('Changed checkpoint: '+k)
        saved = torch.load(path,map_location='cpu',weights_only=False)
        source = fitted[base] if k=='JOD' else fitted['JOD']['sha256']
        if saved['source']!=source or saved['epoch']!=fitted[k]['epoch']:
            raise ValueError('Unexpected training source')
        if k=='JOD':
            net.load_state_dict(saved['model'], strict=True)
        elif k=='JF':
            net.refiner = jf.jf.Refiner().cuda()
            net.refiner.load_state_dict(saved['model'], strict=True)
        else:
            net.ef.load_state_dict(saved['head'], strict=True)
    live.prune(net.backbone)
    net.ef.full_mass = True
    net.eval().requires_grad_(False)
    eps, = {m.eps for m in net.seg.modules() if isinstance(m,torch.nn.LayerNorm)}
    package = ckpt/(arm+'.pt')
    if not package.exists():
        version = live.DETAIL_VERSION if hasattr(net,'pair_detail') else live.FULL_MASS_VERSION
        atomic_torch_save(dict(version=version,config=json.loads(json.dumps(exp.native_config)),
                               seg_eps=eps,model=net.state_dict(),sources=fitted),package)
    new = live.load(package, 'cuda')
    if not new.ef.full_mass or je.signature(new)!=je.signature(net):
        raise ValueError('Bundle reload mismatch')
    return new, file_hash(package)


def rename(obj, arm='T6'):
    """Reuse JAlign's paired whole-stream report, without mislabeling the candidate."""
    if isinstance(obj, dict):
        return {k.replace('JAlign',arm):rename(v,arm) for k,v in obj.items()}
    if isinstance(obj, list):
        return [rename(v,arm) for v in obj]
    return arm if isinstance(obj,str) and obj=='JAlign' else obj


def evaluate(models, data, anchor, dest, split, smoke, *, arm='T6', val_check=None):
    # The old reporter owns the exact JR cohort, including the reference VAL replay checks.
    if split not in ('val','test') or (split=='test' and (smoke or not (dest/'TEST_LOCK.json').exists()
                                                        or not (dest/'decision.json').exists())):
        raise ValueError('No locked candidate')
    temp = dest/'paired'
    temp.mkdir(exist_ok=True)
    out = rename(report.evaluate(models,data,anchor,temp,split,smoke),arm)
    if not smoke:
        expected = (1279,1131,1288,2576) if split=='val' else (1267,1104,1276,2552)
        if tuple(out['coverage'][k] for k in ('ef','ef128','seg','targets'))!=expected:
            raise ValueError('Wrong natural cohort')
        if split=='val':
            for name in ('val_ef.csv','val_seg.csv'):
                csv_rows(dest/name,rename(jm.table(temp/name),arm))
            decision = t6.decision(out,arm)
            if val_check is not None:
                val_check(dest,decision)
            lock_selection(dest/'decision.json', decision)
    write_json(dest/(split+'.json'),out)


def plot(dest, fitted, origin):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for ax, (stage,col,title) in zip(axes.flat, [
            ('JO','val_joint_score','JO: VAL joint score'), ('JO','val_instant','JO: VAL M128 (pp)'),
            ('JO','val_dice_mean','JO: VAL patient Dice'), ('JOD','dice','JOD: VAL patient Dice'),
            ('JA','M','JA: VAL M128 (pp)'), ('JF','dice','JF: VAL patient Dice')],strict=True):
        rows = jm.table(dest/(stage+'.csv' if stage in ('JO','JA') else stage+'/metrics.csv'))
        ax.plot([int(r['epoch']) for r in rows],[float(r[col]) for r in rows],color='#006b70',marker='.')
        epochs = (origin['epochs'] if 'epochs' in origin else origin['pair']) if stage=='JO' else [fitted[stage]['epoch']]
        for epoch in epochs:
            ax.axvline(epoch,color='#ad4924',ls=':')
        ax.set(xlabel='Epoch',title=title)
    fig.savefig(dest/'training.png',dpi=150)
    plt.close(fig)


def run(cfg,p,dest,ckpt):
    lock_selection(dest/'protocol.json',p)
    exp, initial, origin = joint(cfg,p,dest,ckpt)
    finish(exp,initial,cfg,p,origin,dest,ckpt)


def finish(exp, initial, cfg, p, origin, dest, ckpt, *, arm='T6', base='JO2', common=COMMON, formal=FORMAL,
           val_check=None):
    smoke = p['smoke']
    if (dest/'fitted.json').exists():
        fitted = read(dest/'fitted.json')
        if fitted[base]!=origin['sha256']:
            raise ValueError('Changed joint anchor')
    else:
        fitted = fit(exp,initial,cfg,p,origin,dest,ckpt,base=base)
        gc.collect()
        torch.cuda.empty_cache()
    new, sha = assemble(exp,ckpt,fitted,arm=arm,base=base)
    models = dict(JR=live.load(report.SOURCE,'cuda'), JAlign=new)
    case = next(c for c in jf._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])['train']
                if c['frames']>=256)
    x = jm.frames(case,0,256)[None].cuda()
    mirror = report.jr.mirror(new,exp.model,x)
    write_json(dest/'mirror.json',mirror)
    anchor = cfg['stages'][0]['anchor']
    if not smoke:
        plot(dest,fitted,origin)
        if not (dest/'timing.json').exists():
            write_json(dest/'timing.json',rename(report.timing(models,x),arm))
    if not (dest/'val.json').exists():
        evaluate(models,exp.val,anchor,dest,'val',smoke,arm=arm,val_check=val_check)
    if not smoke:
        lock_selection(dest/'TEST_LOCK.json',{arm:sha, 'JR':p['JR'], 'fitted':fitted,
                                              'decision':file_hash(dest/'decision.json')})
        if not (dest/'test.json').exists():
            evaluate(models,jo.parent.heldout(cfg,exp),anchor,dest,'test',False,arm=arm)
    mark_done(dest,common if smoke else formal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=safe_name)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,p = plan(args.tag,smoke)
    if args.action=='plan':
        print(p)
        return
    dest,ckpt = ROOT/'result'/p['tag'], ROOT/'ckpt'/p['tag']
    ckpt.mkdir(parents=True,exist_ok=True)
    with run_lock(dest):
        if not verify_done(dest):
            run(cfg,p,dest,ckpt)
        elif read(dest/'protocol.json')!=p:
            raise ValueError('Already sealed with a different protocol')
        if not smoke:
            archive(dest,FORMAL)


if __name__=='__main__':
    main()
