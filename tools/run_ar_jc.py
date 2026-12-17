"""JC: FP32 equivalence and timing of three schedules of one sealed JE predictor."""
import argparse
import csv
import copy
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jc as jc, ar_je as je
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_ja as ja,run_ar_je as base
from tools.run_ar_rolling import opaque,frames
from tools.ar_rolling_stats import paired
from tools.run_patch8_stage_a import read,lock_selection
from utils.final_temporal_data import _load_manifest,build_manifest

ROOT = base.parent.FS/'outputs_ar_jc'
JA = ja.ROOT/'result/ar_ja_20261217'
MODES = ('raw','projected','folded')
SIZES = dict(raw=100100,projected=7940,folded=3096)
LIMIT = .0001


def plan(tag,smoke):
    cfg,_,p,_,path = base.plan(tag,smoke)
    if not verify_done(ja.JE) or not verify_done(JA):
        raise ValueError('Prior arms not complete')
    ref = read(ja.JE/'TEST_LOCK.json')
    if ref['parent']!=p['sha256'] or not read(ja.JE/'decision.json')['candidate']['JE']:
        raise ValueError('Not the approved JE base')
    protocol = dict(parent=p['sha256'],sha256=p['sha256'],reference=ref,smoke=smoke,tolerance=LIMIT,
        code=[file_hash(k) for k in (__file__,jc.__file__,je.__file__)],
        previous_seal=file_hash(ja.JE/'DONE.json'),JA_compatible=read(JA/'decision.json')['candidate'],
        scope='locked JE only, FP32 no refitting; compare all mature reads through final complete L16',
        benchmark='one same TRAIN patient >=256 if possible, 3 warmup and 21 interleaved repetitions, full masks, sync per step')
    return cfg,protocol,path


@torch.no_grad()
def one(net,x,mode,pos,*,capture=False):
    state = None
    s = jc.Stream(net.ef,mode,pos)
    timings,storage,peaks,reads,masks = [],[],[],[],[]
    torch.cuda.synchronize()
    for clip in x.split(16,1):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = net.backbone.stream_clip(clip,state)
        state = out['final_state']
        labels = net.seg(out['features'].flatten(0,1),14).argmax(1).repeat_interleave(2,0)
        d = out['frame_outputs'] if mode=='raw' else out['frame_outputs'][:,::2]
        y = s.push(d.mean(2))
        if capture:
            masks.append(labels)
            if y is not None:
                reads.append(y)
        del out,d,labels,y
        torch.cuda.synchronize()
        timings.append((time.perf_counter()-start)*1000)
        storage.append(s.storage(state))
        peaks.append(torch.cuda.max_memory_allocated())
    if set(storage[3:])!={SIZES[mode]}:
        raise ValueError('Persistent storage mismatch: '+str(storage))
    if capture:
        return torch.cat(reads).cpu(),torch.cat(masks).cpu()
    return timings,storage,peaks


@torch.no_grad()
def benchmark(net,x,pos):
    checks = {k:one(net,x,k,pos,capture=True) for k in MODES}
    for key in MODES:
        torch.testing.assert_close(checks[key][0],checks['raw'][0],atol=LIMIT,rtol=0)
        if not torch.equal(checks[key][1],checks['raw'][1]):
            raise ValueError('Pixel mismatch')
    events = {k:[] for k in MODES}
    for i in range(24):
        for j in range(3):
            mode = MODES[(i+j)%3]
            event = one(net,x,mode,pos)
            if i>=3:
                events[mode].append(event)
    result = {}
    pct = lambda a:np.percentile(a,[50,95]).tolist()
    for key,logs in events.items():
        t = np.asarray([v[0] for v in logs])
        peaks = np.asarray([v[2] for v in logs])
        result[key] = dict(live_bytes=logs[0][1],peak_allocated=int(peaks.max()),
            peak_per_step=peaks.max(0).tolist(),step_ms_p50_p95=np.percentile(t,[50,95],axis=0).T.tolist(),
            all_ms=pct(t.sum(1)),first_clip_ms=pct(t[:,0]),through_first_ef_ms=pct(t[:,:4].sum(1)),
            update_ms=pct(t[:,4:]),repetitions=len(t),identical_frames=x.size(1))
    return result


def archived():
    rows = {}
    with (ja.JE/'val_reads.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            key = r['case'],int(r['end'])
            if key in rows:
                raise ValueError('Duplicate VAL observation')
            rows[key] = float(r['JE']),float(r['parent']),float(r['target']),int(r['nframes'])
    return rows


@torch.no_grad()
def evaluate(net,cases,split,pos,batch_size,dest,smoke,parent_head):
    parent_head.cuda()
    ds = base.Prefix(cases,max(c['frames'] for c in cases))
    batches = list(base.batches(ds.lengths,batch_size))
    loader = torch.utils.data.DataLoader(ds,batch_sampler=batches,num_workers=2,prefetch_factor=1)
    results = {k:np.full((len(ds),max(ds.lengths)-3),np.nan) for k in (*MODES,'official','JOD')}
    count,start = 0,time.perf_counter()
    for j,(idx,x) in enumerate(zip(batches,loader,strict=True)):
        state = None
        streams = {k:jc.Stream(net.ef,k,pos) for k in MODES}
        original = je.Online(net.ef,True)
        parent = je.Online(parent_head,False)
        for step,clip in enumerate(x.cuda().split(16,1)):
            out = net.backbone.stream_clip(clip,state)
            state = out['final_state']
            # The frozen dense mask is emitted once and shared. Independently replay masks in timing.
            masks = net.seg(out['features'].flatten(0,1),14).argmax(1).repeat_interleave(2,0)
            desc = out['frame_outputs']
            full,native = desc.mean(2),desc[:,::2].mean(2)
            if not torch.equal(desc[:,::2],desc[:,1::2]):
                raise ValueError('Unexpected expansion')
            del out,masks,desc
            y = dict(official=original.push(full),JOD=parent.push(full))
            for key,s in streams.items():
                y[key] = s.push(full if key=='raw' else native)
            if step<3:
                if any(v is not None for v in y.values()):
                    raise ValueError('Premature EF')
                continue
            for key,val in y.items():
                results[key][idx,step-3] = val.cpu().numpy()
        count += len(idx)
        if j%16==0 or count==len(ds):
            print(split,count,len(ds),round(time.perf_counter()-start,1),'s',flush=True)
    keep = np.arange(max(ds.lengths)-3)[None,:]<(np.array(ds.lengths)-3)[:,None]
    if not all(np.array_equal(np.isfinite(y),keep) for y in results.values()):
        raise ValueError('Unmatched reads')
    eligible = keep[:,4]
    target = np.array([float(c['ef']) for c in cases])
    desc = dict(patients=count,mature=int(eligible.sum()),readings=int(keep.sum()),
                real_complete_frames=16*sum(ds.lengths),seconds=time.perf_counter()-start)
    if not smoke and desc['mature']!={'val':1131,'test':1104}[split]:
        raise ValueError('Wrong cohort')
    parent_head.cpu()
    desc['full_video'] = jc.full_video(dict(JOD=results['JOD'],JE=results['official']),target,
                         [c['frames'] for c in cases],paired)
    for k in (*MODES,'official'):
        y = results[k]
        d = abs(y[keep]-results['official'][keep])
        desc[k] = dict(base.metrics(y,target),mae128=float(abs(y[eligible,4]-target[eligible]).mean()),
                       max_abs_pp=float(d.max()),mean_abs_pp=float(d.mean()),over_limit=int((d>LIMIT).sum()))
    if split=='val':
        reference = archived()
        rows = []
        mismatch = []
        for i,j in zip(*keep.nonzero()):
            key = opaque(cases[i]['patient']),int(64+j*16)
            if key[1]<=256:
                value,parent_value,t,n = reference.pop(key)
                if (t,n)!=(target[i],cases[i]['frames']):
                    raise ValueError('Changed VAL label or length')
                mismatch.append((abs(results['official'][i,j]-value),abs(results['JOD'][i,j]-parent_value)))
            rows.append(dict(case=key[0],end=key[1],target=target[i],
                             **{k:y[i,j] for k,y in results.items()}))
        if not smoke and reference:
            raise ValueError('Incomplete VAL replay')
        desc['archive'] = dict(n=len(mismatch),max_abs_pp=float(np.max(mismatch)),
                               JE_JOD_max=np.max(mismatch,axis=0).tolist())
        if not smoke:
            csv_rows(dest/'val_reads.csv',rows)
    write_json(dest/(split+'.json'),desc)
    print(split,desc,flush=True)
    if any(desc[k]['over_limit'] for k in MODES) or (split=='val' and desc['archive']['max_abs_pp']>LIMIT):
        raise ValueError('Numerical tolerance failed')
    return desc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg,protocol,path = plan(args.tag,smoke)
    print(protocol,flush=True)
    if args.action=='plan':
        return
    dest = ROOT/'result'/(args.tag+('_smoke' if smoke else ''))
    with run_lock(dest):
        if verify_done(dest):
            return
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        manifest_path = cfg['data']['ef_recipe']['data']['manifest']
        manifest = _load_manifest(manifest_path)
        if ('test' in manifest or file_hash(manifest_path)!=read(ja.JE/'protocol.json')['manifest']
                or (len(manifest['train']),len(manifest['val']))!=(7427,1279)):
            raise ValueError('Changed manifest')
        net = base.parent.experiment(cfg).model.cuda()
        base.jod.jo.load_net(net,path)
        net.requires_grad_(False)
        parent_head = copy.deepcopy(net.ef).cpu()
        net.ef = ja.reference(net,'JE',protocol)
        pos = jc.positions(net.ef)
        protocol.update(model=base.signature(net),parameter_count=sum(p.numel() for p in net.parameters()),
                        parameter_bytes=sum(p.numel()*p.element_size() for p in net.parameters()),
                        position_bytes=pos.untyped_storage().nbytes(),timing='cached position in all three; input and model included in allocated peak, not in persistent bytes')
        lock_selection(dest/'protocol.json',protocol)
        val = manifest['val'][:32] if smoke else manifest['val']
        runtime = read(ja.JE/'runtime.json')
        result = evaluate(net,val,'val',pos,runtime['batch'],dest,smoke,parent_head)
        names = ['protocol.json','val.json']
        if smoke:
            mark_done(dest,names)
            return
        lock_selection(dest/'TEST_LOCK.json',dict(model=protocol['model'],sha256=protocol['reference']['JE']['sha256'],
                       tolerance=LIMIT,val_max={k:result[k]['max_abs_pp'] for k in MODES}))
        video = next(c for c in manifest['train'] if c['frames']>=256)
        timing = dict(case=opaque(video['patient']))
        for end in (128,256):
            timing[str(end)] = benchmark(net,frames(video,0,end)[None].cuda(),pos)
            print(end,timing[str(end)],flush=True)
        write_json(dest/'timing.json',timing)
        dev = {c['patient'] for c in manifest['train']+manifest['val']}
        test = build_manifest(Path(manifest['root']),seed=cfg['data']['seed'],recent_frames=64,
                              local_frames=16,max_prefix=0,splits=('test',),minimum_frames=64)['test']
        if len(test)!=1267 or dev.intersection(c['patient'] for c in test) or len({c['patient'] for c in test})!=len(test):
            raise ValueError('Invalid TEST cohort')
        evaluate(net,test,'test',pos,runtime['batch'],dest,False,parent_head)
        if protocol['model']!=base.signature(net):
            raise ValueError('Unexpected model change')
        mark_done(dest,names+['TEST_LOCK.json','timing.json','val_reads.csv','test.json'])


if __name__=='__main__':
    main()
