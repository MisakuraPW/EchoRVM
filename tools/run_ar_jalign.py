"""JAlign: short joint adaptation of JR. No new deployment components."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from research_pipeline import ar_jalign as align,ar_jm as live,ar_joint_stream as js,ar_jc
from research_pipeline.artifacts import file_hash,layout,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name,validate
from research_pipeline.cli import execute
from research_pipeline.engine import csv_rows
from tools import run_ar_joint_stream as parent,run_ar_jr as jr,run_ar_jm as jm,run_ar_je as je
from tools.run_patch8_stage_a import read,lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = parent.FS/'outputs_ar_jalign'
BASE = jr.ROOT/'result/ar_jr_20261218'
SOURCE = jr.ROOT/'ckpt'/BASE.name/'JR.pt'
ARMS = ('JR','JAlign')


def plan(tag,smoke,variant='JAlign'):
    if (not verify_done(BASE) or file_hash(SOURCE)!=align.SOURCE
            or read(BASE/'TEST_LOCK.json')['JR']!=align.SOURCE):
        raise ValueError('JR not locked')
    baseline = read(BASE/'val.json')
    anchor = dict(instant=baseline['prefix_cohorts']['128']['all']['M']['JR'],
                  dice=baseline['shared_seg']['dice_mean'])
    cfg,_ = parent.plan(tag,smoke)
    cfg.update(adapter='research_pipeline.ar_jalign:build',
               run=dict(root=str(ROOT),tag=tag+('_smoke' if smoke else '')),
               stages=[dict(id='JAlign',kind='joint',mode='finetune',source=str(SOURCE),
                            anchor=anchor,variant=variant,reference_seal=file_hash(BASE/'DONE.json'))])
    cfg['training'].update(epochs=1 if smoke else 6,patience=None if smoke else 3,
                           lr=1e-6,effective_batch=4 if smoke else 16,
                           save_epochs=[],checkpoint_every=10,tensorboard=False)
    cfg['runtime'].update(batch_candidates=[2,4,8],thread_candidates=[2],checkpoint_candidates=[False],
                          probe_updates=3,probe_warmup_updates=1,min_free_gb=8)
    if variant!='JAlign':
        cfg['training']['patience'] = None
    return validate(cfg)


def probe(exp):
    net = exp.model.eval()
    exp.train.set_epoch(0)
    def eligible(i):
        r = exp.train[i]
        a,b = r['targets']
        return b//16*16-32<=a<b//16*16 and (r['mask'].flatten(1).sum(1)>0).all()
    i = next(i for i,(_,ts,n,_) in enumerate(exp.train.records)
             if exp.train.labels[i] is not None and ts and 128<=n<=224 and exp.train.cases[i]['frames']>=128
             and (not hasattr(net,'carry') or eligible(i)))
    sample = [exp.train[i]]
    reader = align.FullMass(trace=True)
    pred,logits = align.stream(net,sample,reader,recompute=True)
    with torch.no_grad():
        actual,_ = live.packed(net,sample)
        torch.testing.assert_close(actual[0][:len(pred[0])],pred[0],atol=.0001,rtol=0)
    params = list(net.backbone.memory.parameters())
    grads = torch.autograd.grad(pred[0][4],[reader.trace[0],*params],retain_graph=True,allow_unused=True)
    old = grads[0][:,:16].norm()
    recurrent = sum(g.square().sum() for g in grads[1:] if g is not None).sqrt()
    terms = align.pieces(net,sample,pred,logits)
    if torch.autograd.grad(terms[2],logits,allow_unused=True,retain_graph=True)[0] is not None:
        raise ValueError('JF branch leaked into primary supervision')
    net.train()
    opt = torch.optim.AdamW(exp.optimizer_groups(),weight_decay=.01)
    selected = {k:next(p for p in getattr(net,k).parameters() if p.requires_grad and p.ndim>=2)
                for k in ('backbone','ef','seg','refiner')}
    if hasattr(net,'carry'):
        selected['carry'] = net.carry[1].weight
    if hasattr(net.ef,'revision'):
        selected['revision'] = net.ef.revision
    before = {k:v.detach().clone() for k,v in selected.items()}
    loss = exp.loss(sample)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    checks = dict(exit_grad=float(old),recurrent_grad=float(recurrent),loss=float(loss.detach()),
                  **{k:float((v.detach()-before[k]).norm()) for k,v in selected.items()})
    if not all(np.isfinite(x) and x>0 for x in checks.values()):
        raise ValueError(checks)
    print('JAlign TRAIN preflight',checks,flush=True)
    return checks


def bundle(checkpoint,path):
    snap = torch.load(checkpoint,map_location='cpu',weights_only=False)
    base = torch.load(SOURCE,map_location='cpu',weights_only=True)
    clean = {k:v for k,v in snap['model'].items() if not k.startswith('carry.')}
    if 'ef.revision' in clean:
        base['version'] = live.REVISION_VERSION
    base.update(model=clean,sources=dict(JR=align.SOURCE,JAlign=file_hash(checkpoint)),
                training=path.stem,epoch=snap['epoch'])
    if not path.exists():
        atomic_torch_save(base,path,min_free_gb=6)
    net = live.load(path,'cuda')
    if (not net.ef.full_mass or net.state_dict().keys()!=clean.keys()
            or any(not torch.equal(v.cpu(),clean[k]) for k,v in net.state_dict().items())):
        raise ValueError('Independent deployment reload mismatch')
    return net


@torch.no_grad()
def timing(models,x):
    output = {}
    for n in (128,256):
        traces = {k:[] for k in ARMS}
        peak = {k:[] for k in ARMS}
        storage = {}
        for i in range(23):
            for k in (ARMS if i%2==0 else ARMS[::-1]):
                torch.cuda.reset_peak_memory_stats()
                ts,memory = jm.measure([models[k]],x[:,:n],k)
                if any(value != live.expected_live_bytes(models[k]) for value in memory[3:]):
                    raise ValueError('Unexpected persistent storage')
                storage[k] = memory
                if i>=3:
                    traces[k].append(ts)
                    peak[k].append(torch.cuda.max_memory_allocated())
        output[str(n)] = {k:dict(je.summarize_times(traces[k],storage[k]),
                                  per_clip_ms=np.percentile(traces[k],[50,95],axis=0).tolist(),
                                  peak_allocated_with_both_models=max(peak[k])) for k in ARMS}
    return output


def summarize(rows,data,anchor,dest,split,smoke):
    lengths = {c['patient']:c['frames'] for c in data.cases}
    ef,seg,stats = {},{},{}
    for arm in ARMS:
        stats[arm] = js.reduce(rows[arm],anchor)[0]
        ef[arm] = {r['patient']:r for r in rows[arm] if r['view']=='ef'}
        seg[arm] = {(r['patient'],int(r['source_frame'])):r for r in rows[arm] if r['view']=='seg'}
    size = data.stats()
    if (ef['JR'].keys()!=ef['JAlign'].keys() or seg['JR'].keys()!=seg['JAlign'].keys()
            or len(ef['JR'])!=size['ef'] or len(seg['JR'])!=size['targets']
            or any(s['patients']!=size['seg'] or s['ef128']!=size['ef128'] for s in stats.values())):
        raise ValueError('Cohort changed')
    people = list(ef['JR'])
    n = np.array([lengths[k] for k in people])
    target = np.array([ef['JR'][k]['target'] for k in people])
    y = {k:np.full((len(n),max(9,int(n.max())//16-3)),np.nan) for k in ARMS}
    for i,case in enumerate(people):
        for k in ARMS:
            record = ef[k][case]
            if record['target']!=target[i]:
                raise ValueError('Unmatched EF target')
            y[k][i,:n[i]//16-3] = record['readings']
    full = ar_jc.full_video(y,target,n,je.paired,ARMS)
    cohorts = {str(t):je.groups(dict(y,parent=y['JR']),target,t,[('JAlign','JR')]) for t in (128,192)}
    stable = n>=80
    jumps = {k:np.nanmean(abs(np.diff(v[stable],axis=1)),1) for k,v in y.items()}
    patients = sorted({key[0] for key in seg['JR']})
    def pair(fields):
        return je.paired(fields['JAlign'][:,None],fields['JR'][:,None])[0].tolist()
    scores = {k:{p:[] for p in patients} for k in ARMS}
    phase = {}
    for key,r in seg['JR'].items():
        for k in ARMS:
            item = seg[k][key]
            if (item['phase'],item['target_pixels'])!=(r['phase'],r['target_pixels']):
                raise ValueError('Different tracing')
            scores[k][key[0]].append(100*item['dice'])
            phase.setdefault(r['phase'],{a:[] for a in ARMS})[k].append(100*item['dice'])
    if any(len(s)!=2 for s in scores['JR'].values()):
        raise ValueError('Two tracings required')
    report = dict(coverage=size,metrics=stats,full_video=full,prefix_cohorts=cohorts,
                  stability=dict(n=int(stable.sum()),paired=pair(jumps)),
                  patient_dice_pp=pair({k:np.array([np.mean(s[p]) for p in patients]) for k,s in scores.items()}),
                  phase_pp={ph:{k:float(np.mean(v)) for k,v in d.items()} for ph,d in phase.items()},
                  paired_order=['JAlign','JR','delta','low','high'])
    geometry = {}
    for k in ARMS:
        relative = {}
        areas = {p:[] for p in patients}
        for (p,_),r in seg[k].items():
            a,b = r['target_pixels'],r['predicted_pixels']
            if a>0:
                relative.setdefault(r['phase'],[]).append(100*(b-a)/a)
            areas[p].append((a,b))
        eligible = [sorted(pair) for pair in areas.values() if min(t for t,_ in pair)>0 and pair[0][0]!=pair[1][0]]
        errors = np.array([100*(s/l-ps/max(pl,1)) for (s,ps),(l,pl) in eligible])
        geometry[k] = dict(n=len(errors),shortening_mae_pp=float(abs(errors).mean()) if len(errors) else None,
                           phase_relative_bias_pct={ph:float(np.mean(x)) for ph,x in relative.items()})
    report['mask_geometry_not_EF'] = geometry
    if split=='val' and not smoke:
        old = {(r['case'],int(r['end'])):r for r in jm.table(BASE/'val_ef.csv')}
        table = []
        for i,p in enumerate(people):
            for j in range(n[i]//16-3):
                end = 64+16*j
                key = jm.opaque(p)
                original = old.pop((key,end))
                if int(original['nframes'])!=n[i] or abs(float(original['JR'])-y['JR'][i,j])>.0001:
                    raise ValueError('Parent EF mismatch')
                table.append(dict(case=key,end=end,nframes=int(n[i]),target=float(target[i]),
                                  **{k:y[k][i,j] for k in ARMS}))
        if old:
            raise ValueError('Incomplete EF replay')
        csv_rows(dest/'val_ef.csv',table)
        prior = {(r['case'],int(r['f'])):r for r in jm.table(BASE/'val_seg.csv')}
        frames = []
        for key in seg['JR']:
            case,t = jm.opaque(key[0]),key[1]
            old = prior.pop((case,t))
            for k in ARMS:
                item = seg[k][key]
                fields = dict(t=int(item['target_pixels']),p=int(item['predicted_pixels']),tp=int(item['intersection']))
                if k=='JR' and any(int(old[c])!=v for c,v in fields.items()):
                    raise ValueError('Parent segmentation mismatch')
                frames.append(dict(case=case,f=t,model=k,dice=item['dice'],phase=item['phase'],**fields))
        if prior:
            raise ValueError('Incomplete mask replay')
        csv_rows(dest/'val_seg.csv',frames)
    return report


def gate(report):
    values = report['full_video']['all']
    delta = {k:values['JAlign'][k]['mae']-values['JR'][k]['mae'] for k in ('first','instant','last_real')}
    groups = report['prefix_cohorts']['128']
    def change(key):
        return groups[key]['M']['JAlign']-groups[key]['M']['JR']
    def diff(key):
        return 100*(report['metrics']['JAlign'][key]-report['metrics']['JR'][key])
    return align.accept(delta,change('all'),change('under50'),diff('dice_mean'),diff('dice_global_mean'))


@torch.no_grad()
def evaluate(models,data,anchor,dest,split,smoke):
    rows = {k:[] for k in ARMS}
    start = time.perf_counter()
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        for k,net in models.items():
            rows[k].extend(js.rows_for(batch,*live.packed(net,batch)))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(batch),len(data),round(time.perf_counter()-start,2),flush=True)
    report = summarize(rows,data,anchor,dest,split,smoke)
    report['seconds'] = time.perf_counter()-start
    write_json(dest/(split+'.json'),report)
    return report


def endpoint(cfg,smoke):
    d = layout(cfg,'JAlign')
    summary = read(d['result']/'summary.json')
    if not verify_done(d['result']) or not summary['best_file']:
        raise ValueError('Not VAL locked')
    dest = layout(cfg)['result']/'deployment'
    with run_lock(dest):
        if verify_done(dest):
            return
        exp = parent.experiment(cfg)
        exp.model.cpu()
        file = d['ckpt']/summary['best_file']
        if file_hash(file)!=summary['checkpoints'][file.name]['sha256']:
            raise ValueError('Changed winner')
        arm = cfg['stages'][0]['variant']
        path = d['ckpt']/(arm+'.pt')
        models = dict(JR=live.load(SOURCE,'cuda'),JAlign=bundle(file,path))
        protocol = dict(epoch=summary['selected_epoch'],JR=align.SOURCE,bundle=file_hash(path),
                        variant=arm,candidate_column='JAlign',
                        revision=models['JAlign'].ef.revision.tolist() if hasattr(models['JAlign'].ef,'revision') else None,
                        selected=file_hash(file),runner=file_hash(__file__),scope='additional joint adaptation only')
        lock_selection(dest/'protocol.json',protocol)
        manifest = js._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])
        case = next(c for c in manifest['train'] if c['frames']>=256)
        x = jm.frames(case,0,256)[None].cuda()
        mirror = jr.mirror(models['JAlign'],models['JAlign'],x)
        write_json(dest/'mirror.json',mirror)
        anchor = cfg['stages'][0]['anchor']
        files = ['protocol.json','mirror.json','val.json']
        if not smoke and not (dest/'timing.json').exists():
            write_json(dest/'timing.json',timing(models,x))
        if not (dest/'val.json').exists():
            evaluate(models,exp.val,anchor,dest,'val',smoke)
        if not smoke:
            val = read(dest/'val.json')
            lock_selection(dest/'decision.json',gate(val))
            lock_selection(dest/'TEST_LOCK.json',protocol)
            if not (dest/'test.json').exists():
                evaluate(models,parent.heldout(cfg,exp),anchor,dest,'test',False)
            files += ['timing.json','val_ef.csv','val_seg.csv','decision.json','TEST_LOCK.json','test.json']
        mark_done(dest,files)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    p.add_argument('--variant',choices=('JAlign',*align.night.ARMS),default='JAlign')
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg = plan(args.tag,smoke,args.variant)
    if args.action=='plan':
        print(cfg)
    else:
        if smoke:
            write_json(layout(cfg)['result']/'TRAIN_check.json',probe(parent.experiment(cfg)))
        execute(cfg)
        endpoint(cfg,smoke)
