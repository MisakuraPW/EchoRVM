"""JR: deploy approved full retired mass JA with the locked JM contour path."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from research_pipeline import ar_jm as live, ar_jc, ar_je, ar_joint_stream as js
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jm as jm, run_ar_jq as jq, run_ar_je as je
from tools.run_patch8_stage_a import read,lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = je.parent.FS/'outputs_ar_jr'
JQ = jq.ROOT/'result/ar_jq_20261218'
JM = jq.jh.JM
JA = jm.jc.JA


def plan(tag,smoke):
    if not all(verify_done(d) for d in (JQ,JA,JM,jm.JF)):
        raise ValueError('Incomplete preceding stage')
    if not all(read(d/'decision.json')['candidate'] for d in (JA,jm.JF)):
        raise ValueError('Not approved on VAL')
    ref,locks = read(JM/'TEST_LOCK.json'),read(JA/'TEST_LOCK.json')
    package = jm.ROOT/'ckpt'/JM.name/'JM.pt'
    source = jm.jc.ja.ROOT/'ckpt'/JA.name/'JA.pt'
    if (ref['JOD']!=locks['parent'] or ref['JE']!=locks['JE']['sha256']
            or file_hash(package)!=ref['bundle'] or file_hash(source)!=locks['JA']['sha256']
            or ref['JF']!=read(jm.JF/'TEST_LOCK.json')['JF']['sha256']):
        raise ValueError('Incompatible locked JA/JM')
    cfg,templates = je.parent.plan(tag,smoke)
    protocol = dict(JM=ref,JA=locks['JA'],version=live.FULL_MASS_VERSION,smoke=smoke,
        seals={d.name:file_hash(d/'DONE.json') for d in [JM,JA,jm.JF]},
        code=[file_hash(k) for k in (__file__,live.__file__,jm.__file__,ar_jc.__file__)],
        acceptance='VAL full last gain >=.03, instant no worse, M<=+.01, first/high<=+.05 low<=+.10; masks unchanged, latency <=105%',
        scope='One JM encoder with JF and JA full-mass retirement, no retraining. Last complete L16 ignores a partial tail.')
    return cfg,templates,protocol,package,source


def export(package,source,p,path):
    base = torch.load(package,map_location='cpu',weights_only=True)
    head = torch.load(source,map_location='cpu',weights_only=False)
    if (base['version']!=live.VERSION or head['arm']!='JA' or head['source']!=p['JM']['JOD']
            or head['epoch']!=p['JA']['epoch']):
        raise ValueError('Invalid deployment inputs')
    for name,v in head['head'].items():
        base['model']['ef.'+name] = v
    base['version'] = p['version']
    base['sources'] = dict(JOD=p['JM']['JOD'],JF=p['JM']['JF'],JA=p['JA']['sha256'])
    if not path.exists():
        atomic_torch_save(base,path)
    net = live.load(path,'cuda')
    actual = net.state_dict()
    if (not net.ef.full_mass or actual.keys()!=base['model'].keys()
            or any(not torch.equal(actual[k].cpu(),v) for k,v in base['model'].items())):
        raise ValueError('Changed JR bundle')
    return net


@torch.no_grad()
def mirror(model,base,x):
    stream = live.Live(model)
    state = None
    reader = ar_je.Online(model.ef,'all')
    errors = []
    for chunk in x.split(16,1):
        m,y = stream.push(chunk)
        out = base.backbone.stream_clip(chunk,state)
        state = out['final_state']
        desc = out['frame_outputs'].mean(2)
        logits = base.seg(out['features'].flatten(0,1),14)
        if hasattr(base,'pair_detail'):
            desc,h = base.pair_detail(chunk,out['features'],desc,[16]*len(chunk))
            masks = base.pair_detail.dense(chunk,h,logits,base.refiner)>0
        else:
            masks = base.refiner.dense(chunk,logits)>0
        a = reader.push(desc)
        if not torch.equal(m[0],masks) or (y is None)!=(a is None):
            raise ValueError('Wrong mask or reporting time')
        if y is not None:
            errors.append(float((a-y).abs().max()))
    if not np.isfinite(errors).all() or max(errors)>.0001 or stream.storage()!=live.expected_live_bytes(model):
        raise ValueError('JA full-mass mirror mismatch')
    return dict(max_abs_pp=max(errors),pixels_different=0,reads=len(errors),bytes=stream.storage())


def compare(y,target,lengths):
    full = ar_jc.full_video(y,target,lengths,je.paired,('JM','JR'))
    groups = {str(t):je.groups(dict(y,parent=y['JM']),target,t,[('JR','JM')]) for t in (128,192)}
    end = np.arange(len(lengths)),lengths//16-4
    last = abs(y['JR'][end]-target)
    mean = abs(np.nanmean(y['JM'],1)-target)
    eligible = lengths>=80
    step = {k:np.nanmean(abs(np.diff(v[eligible],axis=1)),axis=1) for k,v in y.items()}
    return dict(full_video=full,prefix_cohorts=groups,parent_column='JM',
        last_JR_minus_mean_JM=je.paired(last[:,None],mean[:,None])[0,2:].tolist(),
        stability=dict(n=int(eligible.sum()),**{k:float(v.mean()) for k,v in step.items()},
                       delta_ci=je.paired(step['JR'][:,None],step['JM'][:,None])[0,2:].tolist()))


def accept(report,timing):
    a = report['full_video']['all']
    group = report['prefix_cohorts']['128']
    def change(k):
        return a['JR'][k]['mae']-a['JM'][k]['mae']
    def delta(key,metric='M'):
        d = group[key][metric]
        return d['JR']-d['JM']
    tests = dict(last=change('last_real')<=-.03,instant=change('instant')<=0,
                 M=delta('all')<=.01,first=max(change('first'),delta('all','mae64'))<=.05,
                 high=delta('50plus')<=.05,low=delta('under50')<=.10,seg=report['same_masks'],
                 latency=timing['JR']['all_ms'][0]<=1.05*timing['JM']['all_ms'][0])
    return dict(split='val',candidate=all(tests.values()),checks=tests)


@torch.no_grad()
def evaluate(net,other,data,anchor,dest,split,smoke):
    rows = []
    reads = []
    start = time.perf_counter()
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        a,m,b = live.packed(net,batch,alt_head=other.ef)
        rows.extend(js.rows_for(batch,a,m))
        for s,x,y in zip(batch,a,b,strict=True):
            if s['ef'] is not None:
                reads.append((jm.opaque(s['patient']),s['nframes'],s['ef'],x.tolist(),y.tolist()))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(batch),len(data),round(time.perf_counter()-start,1),flush=True)
    ref = jm.summary(rows,data,anchor,dest,split,smoke)
    lengths = np.asarray([r[1] for r in reads])
    target = np.asarray([r[2] for r in reads])
    y = {k:np.full((len(reads),max(9,int(lengths.max())//16-3)),np.nan) for k in ('JM','JR')}
    table = []
    for i,(case,n,label,a,b) in enumerate(reads):
        for k,values in zip(y,(a,b)):
            y[k][i,:n//16-3] = values
        if split=='val':
            table.extend(dict(case=case,nframes=n,target=label,end=64+16*t,JM=u,JR=v)
                         for t,(u,v) in enumerate(zip(a,b,strict=True)))
    report = compare(y,target,lengths)
    report.update(same_masks=True,shared_seg={k:v for k,v in ref['metrics'].items()
                  if k.startswith('dice') or k in ('patients','source_frames')},
                  phase=ref['phase'],coverage=data.stats(),seconds=time.perf_counter()-start)
    if split=='val':
        old = {(r['case'],int(r['end'])):r for r in jm.table(JA/'val_reads.csv')}
        differences = []
        for row in table:
            if row['end']<=256:
                src = old.pop((row['case'],row['end']))
                if int(src['nframes'])!=row['nframes'] or abs(float(src['target'])-row['target'])>1e-5:
                    raise ValueError('JA cohort mismatch')
                differences.append(abs(float(src['JA'])-row['JR']))
        if (old and not smoke) or not np.isfinite(differences).all() or max(differences)>.0001:
            raise ValueError(('JA replay mismatch',len(old),max(differences)))
        report.update(JA_max_abs_pp=max(differences),JA_reads=len(differences),JM_replay=ref['audit'])
        if not smoke:
            csv_rows(dest/'val_ef.csv',table)
            lock_selection(dest/'decision.json',accept(report,read(dest/'timing.json')['128']))
    write_json(dest/(split+'.json'),report)
    print(split,report['full_video']['all'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,p,package,source = plan(args.tag,smoke)
    if args.action=='plan':
        print(p)
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest = ROOT/'result'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        exp = jm.experiment(cfg)
        exp.model.cpu()
        net = live.load(package,'cuda')
        path = ROOT/'ckpt'/tag/'JR.pt'
        other = export(package,source,p,path)
        p.update(bundle=file_hash(path),bytes=path.stat().st_size)
        lock_selection(dest/'protocol.json',p)
        case = next(c for c in js._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])['train']
                    if c['frames']>=256)
        x = jm.frames(case,0,256)[None].cuda()
        check = mirror(other,net,x)
        print('JR mirror',check,flush=True)
        write_json(dest/'mirror.json',check)
        if not smoke and not (dest/'timing.json').exists():
            timing = jm.benchmark(net,templates,x[:,:128],extra=other,extra_key='JR')
            write_json(dest/'timing.json',timing)
            other.cuda()
        anchor = cfg['stages'][0]['anchor']
        evaluate(net,other,exp.val,anchor,dest,'val',smoke)
        files = ['protocol.json','val.json','mirror.json']
        if not smoke:
            lock_selection(dest/'TEST_LOCK.json',dict(JR=p['bundle'],JM=p['JM'],JA=p['JA']))
            evaluate(net,other,jm.heldout(cfg,exp),anchor,dest,'test',False)
            files += ['timing.json','decision.json','TEST_LOCK.json','test.json','val_ef.csv','val_seg.csv']
        mark_done(dest,files)


if __name__=='__main__':
    main()
