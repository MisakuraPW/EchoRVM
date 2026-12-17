"""JM: audited single-encoder JE + JF deployment; no optimizer or training."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn

from research_pipeline import ar_jm as jm, ar_joint_stream as js, ar_jc as compact
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jv as jv, run_ar_jc as jc,run_ar_je as je,run_ar_jf as jf
from tools.run_patch8_stage_a import read,lock_selection
from tools.run_ar_joint_stream import experiment,independent,heldout,frames,opaque
from utils.checkpoint import atomic_torch_save

ROOT = je.parent.FS/'outputs_ar_jm'
JV = jv.ROOT/'result/ar_jv_20261218'
JF = jc.ja.JF


def plan(tag,smoke):
    if not all(verify_done(d) for d in [JV,JF,jv.JC]):
        raise ValueError('Missing prerequisite seal')
    cfg,p,path = jc.plan(tag,smoke)
    ref = read(JF/'TEST_LOCK.json')
    c = read(jv.JC/'TEST_LOCK.json')
    if (not read(JF/'decision.json')['candidate'] or ref['parent']!=p['sha256'] or
            c['sha256']!=p['reference']['JE']['sha256'] or c['val_max']['projected']>jc.LIMIT):
        raise ValueError('Not the approved JF/JE sources')
    p.update(refiner=ref['JF'],version=jm.VERSION,source_seals={d.name:file_hash(d/'DONE.json') for d in [JF,jv.JC]},
             scope='one shared JOD forward with JE projected and JF; no training; VAL replay then locked TEST',
             benchmark='TRAIN >=256; 3 warmups + 20 synchronized full dense repeats; FP32; inputs on device',
             code=[file_hash(k) for k in (__file__,jm.__file__,compact.__file__,jf.jf.__file__)])
    return cfg,p,path


def assemble(exp,p,path,ckpt):
    net = exp.model.cuda()
    je.jod.jo.load_net(net,path)
    net.ef = jc.ja.reference(net,'JE',p)
    if je.signature(net)!=read(jv.JC/'protocol.json')['model']:
        raise ValueError('Not the JE model')
    source = jf.ROOT/'ckpt'/JF.name/'best.pt'
    if file_hash(source)!=p['refiner']['sha256']:
        raise ValueError('JF hash mismatch')
    ref = torch.load(source,map_location='cpu',weights_only=False)
    if ref['source']!=p['sha256'] or ref['epoch']!=p['refiner']['epoch']:
        raise ValueError('JF parent mismatch')
    net.refiner = jm.Refiner().cuda()
    net.refiner.load_state_dict(ref['model'])
    net.eval().requires_grad_(False)
    eps, = {m.eps for m in net.seg.modules() if isinstance(m,nn.LayerNorm)}
    config = json.loads(json.dumps(exp.native_config))
    jm.prune(net.backbone)
    if not ckpt.exists():
        atomic_torch_save(dict(version=jm.VERSION,config=config,seg_eps=eps,model=net.state_dict(),
               sources=dict(JOD=p['sha256'],JE=p['reference']['JE']['sha256'],JF=p['refiner']['sha256'])),ckpt)
    deployed = jm.load(ckpt,'cuda')
    if je.signature(net)!=je.signature(deployed):
        raise ValueError('Bundle reload mismatch')
    return deployed


@torch.no_grad()
def replay(net,deployed,x):
    state = None
    ef = je.je.Online(net.ef,True)
    stream = jm.Live(deployed)
    diff = []
    for clip in x.split(16,1):
        out = net.backbone.stream_clip(clip,state)
        state = out['final_state']
        y = ef.push(out['frame_outputs'].mean(2))
        masks = net.refiner.dense(clip,net.seg(out['features'].flatten(0,1),14))>0
        actual,z = stream.push(clip)
        if not torch.equal(masks,actual[0]) or (y is None)!=(z is None):
            raise ValueError('Full-resolution mirror mismatch')
        if y is not None:
            diff.append(float((y-z).abs().max()))
    if not np.isfinite(diff).all() or max(diff)>jc.LIMIT or stream.storage()!=7940:
        raise ValueError('JE replay or storage mismatch')
    stream.reset()
    if stream.storage() or stream.steps:
        raise ValueError('Stream not reset')
    return dict(frames=x.shape[1],mask_disagreements=0,max_abs_pp=max(diff),reads=len(diff))


@torch.no_grad()
def measure(models,x,key):
    dual = key=='dual'
    net = models[0]
    stream = None if dual else jm.Live(net)
    a = b = None
    recent,times,memory = [],[],[]
    torch.cuda.synchronize()
    for clip in x.split(16,1):
        t = time.perf_counter()
        if dual:
            left = net.backbone.stream_clip(clip,a)
            right = models[1].backbone.stream_clip(clip,b)
            a,b = left['final_state'],right['final_state']
            recent = (recent+[left['frame_outputs'].mean(2)])[-4:]
            logits = models[1].head(right['features'].flatten(0,1),14)
            masks = logits.argmax(1).repeat_interleave(2,0)
            y = net.head(torch.cat(recent,1),0)*100 if len(recent)==4 else None
            del left,right,logits
        elif key=='JE':
            out = net.backbone.stream_clip(clip,stream.state)
            stream.state = out['final_state']
            masks = net.seg(out['features'].flatten(0,1),14).argmax(1).repeat_interleave(2,0)
            y = stream.reader.push(out['frame_outputs'][:,::2].mean(2))
            del out
        else:
            masks,y = stream.push(clip)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-t))
        if masks.numel()!=16*112*112 or (y is None)!=(len(times)<4):
            raise ValueError('Incomplete timed outputs')
        memory.append(je.parent._storage_bytes([a,b,*recent]) if dual else stream.storage())
        del masks,y
    return times,memory


@torch.no_grad()
def benchmark(net,templates,x,*,extra=None,extra_key='JH'):
    net.cpu()
    if extra is not None:
        extra.cpu()
    models = dict(dual=independent(templates),JE=[net],JM=[net])
    if extra is not None:
        models[extra_key] = [extra]
    result = {}
    for k,items in models.items():
        for m in items:
            m.eval().cuda()
        for n in (128,256):
            if n>x.shape[1]:
                continue
            traces = []
            torch.cuda.reset_peak_memory_stats()
            for i in range(23):
                times,mem = measure(items,x[:,:n],k)
                if i>=3:
                    traces.append(times)
            row = je.summarize_times(traces,mem)
            row.update(peak_allocated=torch.cuda.max_memory_allocated(),
                       calls=n//16*(2 if k=='dual' else 1),params=sum(p.numel() for m in items for p in m.parameters()))
            result.setdefault(str(n),{})[k] = row
            print('timing',n,k,row['all_ms'],flush=True)
        for m in items:
            m.cpu()
    net.cuda()
    return result


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def audit(dense,ef,smoke):
    ref = {(r['case'],int(r['f'])):r for r in table(JF/'val_seg.csv')}
    seg_errors = []
    for r in dense:
        key = opaque(r['patient']),int(str(r['source_frame']))
        old = ref.pop(key)
        if (int(old['t']),int(old['nframes']))!=(int(str(r['target_pixels'])),int(str(r['nframes']))):
            raise ValueError('Changed target geometry')
        seg_errors.append(int(old['JF_tp'])!=int(str(r['intersection'])) or
                          int(old['JF_p'])!=int(str(r['predicted_pixels'])))
    prior = {(r['case'],int(r['end'])):r for r in table(jv.JC/'val_reads.csv')}
    drift = []
    for r in ef:
        old = prior.pop((r['case'],int(str(r['end']))))
        if not np.isclose(float(old['target']),float(r['target']),atol=1e-5,rtol=0):
            raise ValueError('Changed target EF')
        drift.append(abs(float(old['official'])-float(r['JM'])))
    if (not smoke and (prior or ref)) or any(seg_errors) or not np.isfinite(drift).all() or max(drift)>jc.LIMIT:
        raise ValueError(('VAL archive mismatch',sum(seg_errors),max(drift)))
    return dict(mask_counts_checked=len(seg_errors),different_tp_or_area=sum(seg_errors),
                all_reads=len(drift),max_abs_pp=max(drift))


def summary(rows,data,anchor,dest,split,smoke=False):
    stats = js.reduce(rows,anchor)[0]
    n = data.stats()
    ef = [r for r in rows if r['view']=='ef']
    masks = [r for r in rows if r['view']=='seg']
    if (len(ef),stats['patients'],stats['ef128'],len(masks))!=(n['ef'],n['seg'],n['ef128'],n['targets']):
        raise ValueError('Wrong coverage')
    sizes = {c['patient']:c['frames'] for c in data.cases}
    lengths = np.array([sizes[r['patient']] for r in ef])
    target = np.array([r['target'] for r in ef])
    y = np.full((len(ef),max(9,int(lengths.max())//16-3)),np.nan)
    for i,r in enumerate(ef):
        y[i,:lengths[i]//16-3] = r['readings']
    full = compact.full_video(dict(JM=y),target,lengths,je.paired,('JM',))
    cohorts = {}
    for t in (128,192):
        count = t//16-3
        cohort = {}
        for k,take in [('all',lengths>=t),('under40',(lengths>=t)&(target<40)),
                       ('under50',(lengths>=t)&(target<50)),('50plus',(lengths>=t)&(target>=50))]:
            if take.any():
                fields = je.per_case(y[take,:count],target[take])
                cohort[k] = dict(n=int(take.sum()),**{name:float(z.mean()) for name,z in fields.items()})
        cohorts[str(t)] = cohort
    phase = {k:float(np.mean([r['dice'] for r in masks if r['phase']==k]))
             for k in ('ED','ES') if any(r['phase']==k for r in masks)}
    report = dict(metrics=stats,full_video=full,prefix_cohorts=cohorts,phase=phase,coverage=n)
    if split=='val':
        reads = [dict(case=opaque(r['patient']),end=64+16*i,target=r['target'],JM=v)
                 for r in ef for i,v in enumerate(r['readings'])]
        report['audit'] = audit(masks,reads,smoke)
        if not smoke:
            csv_rows(dest/'val_ef.csv',reads)
            csv_rows(dest/'val_seg.csv',[dict(case=opaque(r['patient']),f=r['source_frame'],t=r['target_pixels'],
                phase=r['phase'],tp=r['intersection'],p=r['predicted_pixels'],dice=r['dice']) for r in masks])
    return report


@torch.no_grad()
def evaluate(net,data,anchor,dest,split,smoke):
    rows = []
    start = time.perf_counter()
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        y,z = jm.packed(net,batch)
        rows.extend(js.rows_for(batch,y,z))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(batch),len(data),round(time.perf_counter()-start,1),flush=True)
    report = summary(rows,data,anchor,dest,split,smoke)
    report['seconds'] = time.perf_counter()-start
    write_json(dest/(split+'.json'),report)
    print(split,report['metrics'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=safe_name)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,p,path = plan(args.tag,smoke)
    if args.action=='plan':
        print(p)
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest = ROOT/'result'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        exp = experiment(cfg)
        ckpt = ROOT/'ckpt'/tag/'JM.pt'
        net = assemble(exp,p,path,ckpt)
        case = next(c for c in js._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])['train']
                    if c['frames']>=256)
        x = frames(case,0,256)[None].cuda()
        p.update(bundle=file_hash(ckpt),bytes=ckpt.stat().st_size,torch=str(torch.__version__),
                 cuda=torch.version.cuda,python=sys.version,case=opaque(case['patient']))
        lock_selection(dest/'protocol.json',p)
        check = replay(exp.model,net,x)
        print('JM',check,flush=True)
        write_json(dest/'mirror.json',check)
        exp.model.cpu()
        anchor = cfg['stages'][0]['anchor']
        evaluate(net,exp.val,anchor,dest,'val',smoke)
        files = ['protocol.json','mirror.json','val.json']
        if not smoke:
            lock_selection(dest/'TEST_LOCK.json',dict(bundle=p['bundle'],source_seals=p['source_seals'],
                           JE=p['reference']['JE']['sha256'],JOD=p['sha256'],JF=p['refiner']['sha256']))
            if not (dest/'timing.json').exists():
                write_json(dest/'timing.json',benchmark(net,je.parent.plan(tag,False)[1],x))
            evaluate(net,heldout(cfg,exp),anchor,dest,'test',False)
            files += ['TEST_LOCK.json','timing.json','test.json','val_seg.csv','val_ef.csv']
        mark_done(dest,files)


if __name__=='__main__':
    main()
