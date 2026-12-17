"""Continue the locked December joint model on a single real trajectory per patient."""
import argparse
import copy
import csv
import gc
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_joint_stream as js
from research_pipeline.ar_natural_seg import decode,observations
from research_pipeline.ar_early_adapt import B1_SHA
from research_pipeline.artifacts import layout,run_lock,mark_done,verify_done,file_hash,write_json
from research_pipeline.cli import configure,execute
from research_pipeline.config import safe_name,validate,stage_config
from research_pipeline.engine import build_experiment,csv_rows
from tools.ar_rolling_stats import paired,read_table
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_ar_rolling import FS,ROOT,frames,opaque,trajectory,model
from tools.run_ar_rolling_ft import SSL
from tools.run_ar_natural_seg import ROOT as SEG,paired as segment_pairs
from tools.run_patch8_stage_a import lock_selection,read,verify_inputs
from utils.final_temporal_data import build_manifest
from utils.final_temporal_streaming import _storage_bytes

OUTPUT = FS/'outputs_ar_joint_stream'
OLD = FS/'outputs_ar_joint'
STAGE = FS/'outputs_cr_stage_a'
TAG = 'patch8_stage_a_v1_AR'
B1 = 'ar_rolling_20261217'
S1 = 'ar_natural_seg_20261217'


def plan(tag,smoke):
    d,s,path,req = locked_checkpoint(OLD,'ar_joint_20261206','joint_ft')
    if s['selected_epoch']!=12 or file_hash(path)!=js.OLD or verify_inputs(d)['source']!=SSL:
        raise ValueError('Expected the original locked shared model')
    base = ROOT/'result'/B1/'rolling'
    nat = SEG/'result'/S1/'natural'
    for folder,key in ((base,'val/summary.json'),(nat,'val.json'),(nat,'decision.json')):
        if file_hash(folder/key)!=read(folder/'DONE.json')[key]:
            raise ValueError('Unsealed development anchor')
    selected = 'S1' if read(nat/'decision.json')['candidate'] else 'S0'
    anchor = dict(instant=read(base/'val/summary.json')['B1']['128']['continuous']['mae_instant_2_5'],
                  dice=read(nat/'val.json')['stats']['all'][selected],seg=selected)
    ref_seg = locked_checkpoint(STAGE,TAG,'seg_full_coverage_ft')[2]
    ref_ef = locked_checkpoint(STAGE,TAG,'ef_l1_ft')[2]
    seg_path = ref_seg if selected=='S0' else locked_checkpoint(SEG,S1,'S1')[2]
    ef_path = locked_checkpoint(ROOT,B1,'B1')[2]
    if file_hash(seg_path)!=read(nat/'TEST_LOCK.json')[selected] or file_hash(ef_path)!=B1_SHA:
        raise ValueError('Anchor weight mismatch')
    cfg = copy.deepcopy(req['config'])
    cfg.pop('stage')
    cfg.update(run=dict(root=str(OUTPUT),tag=tag+('_smoke' if smoke else '')),
        smoke=smoke,adapter='research_pipeline.ar_joint_stream:build',
        stages=[dict(id='JS1',kind='joint',mode='finetune',source=str(path),template=req['source'],
                     ssl_sha=SSL,anchor=anchor)])
    cfg['data'].pop('pair_draws',None)
    cfg['data']['patient_cap'] = 16 if smoke else None
    cfg['training'].update(seed=42,epochs=1 if smoke else 16,patience=None if smoke else 5,
        eval_every=1,min_epochs=0,min_delta=0.,effective_batch=4 if smoke else 16,lr=1e-5,
        weight_decay=.01,betas=[.9,.999],clip_norm=1.,resume_every=1,checkpoint_every=25,
        lr_schedule='constant',warmup_epochs=0,monitor='val_loss',tensorboard=not smoke)
    cfg['runtime'].update(precision='bf16',micro_batch=2,autotune=not smoke,
        batch_candidates=[2,4,8,16],worker_candidates=[0] if smoke else [2,4],
        probe_updates=4,probe_warmup_updates=1,probe_timeout_seconds=300)
    return validate(cfg),(ref_ef,ref_seg,ef_path,seg_path)


def experiment(cfg):
    c = stage_config(cfg,cfg['stages'][0])
    configure(c)
    return build_experiment(c,c['stage']['source'],torch.device('cuda'))


def probe(exp,dest):
    net = exp.model.eval()
    i = next(i for i,(_,ts,n,_) in enumerate(exp.train.records)
             if exp.train.labels[i] is not None and ts and max(ts)>=16 and n<=160)
    samples = [exp.train[i],exp.train[(i+1)%len(exp.train)]]
    with torch.no_grad():
        e,s = js.forward(net,samples,dense=True)
        for row,y in zip(samples,e):
            if y is not None:
                d,_,_ = net.encode(row['video'][None,:64].cuda())
                torch.testing.assert_close(net.ef(d,0)*100,y[:1],rtol=0,atol=.001)
        separate = [js.parts([r],*js.forward(net,[r])) for r in samples]
        expected = [torch.stack([z[k] for z in separate if z[k] is not None]).mean() for k in (0,1)]
    train = js.forward(net,samples,recompute=True)
    parts = js.parts(samples,*train)
    norms = {}
    pars = [(name,p) for name,p in net.backbone.named_parameters() if p.requires_grad]
    for k,(v,target) in enumerate(zip(parts,expected)):
        torch.testing.assert_close(v,target,atol=.001,rtol=0)
        grads = torch.autograd.grad(v,[p for _,p in pars],allow_unused=True,retain_graph=k==0)
        for part in ('blocks.','memory.','feature_fusion.'):
            norm = sum(float(g.norm()) for (name,p),g in zip(pars,grads) if part in name and g is not None)
            if not 0<norm<float('inf'):
                raise ValueError((k,part,norm))
            norms[('ef','seg')[k]+':'+part] = norm
    report = dict(gradient=norms,original_first_read=True,patient_loss_match=True,
                  pixel_differences=int((s.argmax(1)!=train[1].argmax(1)).sum()))
    print('Probe',report,flush=True)
    write_json(dest/'probe.json',report)


def independent(templates):
    a,b,ep,sp = templates
    ef,seg = [model(t,k,torch.device('cpu')) for t,k in ((a,'ef'),(b,'seg'))]
    for net,path in ((ef,ep),(seg,sp)):
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
    return ef,seg


def timed_stream(nets,video,retain=False,*,frame_refiner=None):
    joint = len(nets)==1
    ef,seg = nets[0],nets[-1]
    eh,sh = (ef.ef,seg.seg) if joint else (ef.head,seg.head)
    a,b = None,None
    times,memory,cache,reads,masks = [],[],[],[],[]
    torch.cuda.synchronize()
    for end in range(16,129,16):
        start = time.perf_counter()
        clip = video[:,end-16:end]
        one = ef.backbone.stream_clip(clip,a)
        a = one['final_state']
        two = one if joint else seg.backbone.stream_clip(clip,b)
        b = two['final_state']
        # Compact the descriptor storage, not a view retaining the spatial grid.
        cache.append(one['frame_outputs'].mean(2).contiguous())
        cache = cache[-4:]
        logits = sh(two['features'].flatten(0,1),14)
        labels = (logits.argmax(1).repeat_interleave(2,0) if frame_refiner is None
                  else (frame_refiner.dense(clip,logits)>0).long())
        del logits
        if retain:
            masks.append(labels)
        if len(cache)==4:
            pred = eh(torch.cat(cache,1),0)*100
            if retain:
                reads.append(pred)
            del pred
        del labels,one,two
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
        memory.append(_storage_bytes([a]+([] if joint else [b])+cache))
    if len(set(memory[3:]))!=1:
        raise ValueError('Unbounded storage')
    if retain:
        return torch.cat(reads),torch.cat(masks)
    return times,memory


def benchmark(net,templates,x):
    net.cpu()
    result = {}
    for name in ('two','shared'):
        nets = [net] if name=='shared' else list(independent(templates))
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.memory_allocated()>128*1024**2:
            raise RuntimeError('Extra live CUDA weights before timing')
        for item in nets:
            item.cuda().eval()
        for _ in range(3):
            timed_stream(nets,x)
        torch.cuda.reset_peak_memory_stats()
        events = [timed_stream(nets,x) for _ in range(20)]
        peak = torch.cuda.max_memory_allocated()
        t = np.array([r[0] for r in events])
        pct = lambda a:np.percentile(a,[50,95]).tolist()
        result[name] = dict(params=sum(p.numel() for obj in nets for p in obj.parameters()),
            encoder_calls=8*len(nets),peak_allocated=peak,live_bytes=events[0][1],
            first_clip_ms=pct(t[:,0]),first_ef_step_ms=pct(t[:,3]),through_first_ef_ms=pct(t[:,:4].sum(1)),
            update_ms=pct(t[:,4:]),all_ms=pct(t.sum(1)))
        y,m = timed_stream(nets,x,True)
        row = dict(video=x[0],nframes=128,ef=0.,targets=tuple(range(128)))
        if name=='shared':
            ys,z = js.forward(net,[row],dense=True)
            target = ys[0]
        else:
            target = trajectory(nets[0],x)[0]
            z = decode(nets[1],[row],dense=True)
        torch.testing.assert_close(y,target,atol=.0001,rtol=0)
        if not torch.equal(z.argmax(1),m):
            raise ValueError('Full output replay mismatch')
        for item in nets:
            item.cpu()
        del nets,y,m,target,z
    net.cuda()
    result['method'] = 'FP32, 3 warmups + 20 passes, synchronized at each L16, includes dense masks and repeat, no IO'
    return result


def eval_rows(net,data,name,*,seg=False):
    rows = []
    start = time.perf_counter()
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        if seg:
            targets = [s for s in batch if s['targets']]
            if targets:
                rows.extend(observations(decode(net,targets,dense=True),targets))
        else:
            rows.extend(js.rows_for(batch,*js.forward(net,batch,dense=True)))
        if i%128==0 or i+8>=len(data):
            print(name,i+len(batch),len(data),round(time.perf_counter()-start,2),'s',flush=True)
    return rows


def ef_report(rows,split):
    current = {opaque(r['patient']):r for r in rows if r['view']=='ef' and len(r['readings'])>=5}
    here = ROOT/'result'/B1/'rolling'/split/'B1'
    if not verify_done(here):
        raise ValueError('Invalid B1 archive')
    base = read_table(here)
    if set(current)!={r['case'] for r in base} or len(base)!=(1131 if split=='val' else 1104):
        raise ValueError('Not the locked B1 cohort')
    out = []
    for r in base:
        row = current[r['case']]
        if row['target']!=float(r['target']) or row['fps']!=float(r['fps']):
            raise ValueError('Unmatched EF or FPS')
        item = dict(case=r['case'],target=row['target'])
        for i,t in enumerate(range(64,129,16)):
            item[f'JS1_{t}'] = row['readings'][i]
            item[f'B1_{t}'] = float(r[f'continuous_{t}'])
        out.append(item)
    y = np.array([r['target'] for r in out])
    times = range(64,129,16)
    def features(name):
        err = np.array([[r[f'{name}_{t}'] for t in times] for r in out])-y[:,None]
        return np.column_stack((abs(err),err,abs(err[:,1:]).mean(1),abs(err.mean(1))))
    a,b = features('JS1'),features('B1')
    keys = [f'{k}_{t}' for k in ('mae','bias') for t in times]+['instant','mean5']
    result = {}
    for group,m in [('all',np.isfinite(y)),('under40',y<40),('40to50',(y>=40)&(y<50)),
                    ('under50',y<50),('50plus',y>=50)]:
        if m.any():
            result[group] = dict(n=int(m.sum()),**{k:dict(JS1=x,B1=z,delta=d,lo=lo,hi=hi)
                for k,(x,z,d,lo,hi) in zip(keys,paired(a[m],b[m]))})
    return out,result


def seg_report(original,rows,split,ref):
    frames_out,stats = segment_pairs(original,[r for r in rows if r['view']=='seg'])
    old = read(SEG/'result'/S1/'natural'/(split+'.json'))['stats']['all']
    if (stats['all']['targets']!=old['targets'] or stats['all']['patients']!=old['patients']
            or abs(old[ref]-stats['all']['S0'])>1e-5 or abs(old['global_'+ref]-stats['all']['global_S0'])>1e-5):
        raise ValueError('Segmentation reference replay drift')
    def rename(d):
        return {k.replace('S0','reference').replace('S1','JS1'):v for k,v in d.items()}
    return [rename(d) for d in frames_out],{k:rename(d) for k,d in stats.items()}


def heldout(cfg,exp):
    data = cfg['data']
    seed = data['seed']
    root = Path(js._load_manifest(data['seg_recipe']['data']['coverage_manifest'])['root'])
    em,sm = [build_manifest(root,seed=seed,recent_frames=64,local_frames=16,max_prefix=0,
                            splits=('test',),minimum_frames=n) for n in (64,1)]
    if sm['manifest_sha256']!=read(SEG/'result'/S1/'natural/test.json')['manifest_sha256']:
        raise ValueError('Wrong TEST segmentation manifest')
    test = js.Union(sm,em,'test',seed,allow_test=True)
    dev = {r[0] for ds in (exp.train,exp.val) for r in ds.records}
    if dev.intersection(r[0] for r in test.records) or test.stats()['ef']!=1267:
        raise ValueError('Population mismatch')
    return test


@torch.inference_mode()
def endpoint(cfg,templates,dest):
    tag = cfg['run']['tag']
    d,s,path,req = locked_checkpoint(OUTPUT,tag,'JS1')
    if s['synthetic'] or s['smoke'] or verify_inputs(d)['source']!=js.OLD:
        raise ValueError('Unexpected fitted model')
    with (d/'metrics.csv').open(encoding='utf-8-sig') as f:
        first = min(csv.DictReader(f),key=lambda row:float(row['val_joint_score']))
    if int(first['epoch'])!=s['selected_epoch']:
        raise ValueError('Joint lock disagreement')
    anchor = cfg['stages'][0]['anchor']
    lock_selection(dest/'TEST_LOCK.json',dict(epoch=s['selected_epoch'],anchor=anchor,
        JS1=file_hash(path),B1=B1_SHA,seg_weight=file_hash(templates[3]),selection='minimum VAL J'))
    exp = experiment(cfg)
    net = exp.model.eval()
    old = eval_rows(net,exp.val,'joint12 VAL')
    old_metrics = js.reduce(old,anchor)[0]
    write_json(dest/'old_val.json',old_metrics)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
    i = next(i for i,c in enumerate(exp.val.cases) if c['frames']>=128)
    latency = benchmark(net,templates,exp.val[i]['video'][None,:128].cuda())
    write_json(dest/'timing.json',latency)
    for split in ('val','test'):
        data = exp.val if split=='val' else heldout(cfg,exp)
        current = eval_rows(net,data,split+'/JS1')
        ef_rows,ef = ef_report(current,split)
        ref = model(templates[1],'seg',torch.device('cpu'))
        ref.load_state_dict(torch.load(templates[3],map_location='cpu',weights_only=False)['model'],strict=True)
        seg_rows,seg = seg_report(eval_rows(ref.cuda(),data,split+'/seg',seg=True),current,split,anchor['seg'])
        del ref
        metrics = js.reduce(current,anchor)[0]
        if split=='val':
            if abs(ef['all']['instant']['B1']-anchor['instant'])>1e-6:
                raise ValueError('EF anchor mismatch')
            csv_rows(dest/'val_ef.csv',ef_rows)
            csv_rows(dest/'val_seg.csv',seg_rows)
            lock_selection(dest/'decision.json',dict(J=metrics['joint_score'],tolerance=metrics['joint_score']<=1,
                epoch=s['selected_epoch'],epoch_J=float(first['val_joint_score']),split='val'))
        else:
            metrics.pop('joint_score')
        print(split,metrics,flush=True)
        write_json(dest/(split+'.json'),dict(ef=ef,seg=seg,reference=anchor['seg'],metrics=metrics,
            coverage=data.stats(),protocol='EF complete 128 cohort; segmentation all traces, phase by annotated area'))
    mark_done(dest,['protocol.json','TEST_LOCK.json','old_val.json','val.json','test.json','decision.json',
                    'val_ef.csv','val_seg.csv','timing.json'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg,templates = plan(args.tag,smoke)
    print(cfg['stages'],cfg['training'],flush=True)
    if args.action=='plan':
        return
    dest = layout(cfg)['result']/'joint_stream'
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with run_lock(dest):
        if verify_done(dest):
            return
        if shutil.disk_usage(OUTPUT).free<5*1024**3:
            raise OSError('Not enough disk')
        lock_selection(dest/'protocol.json',dict(config=cfg,code=file_hash(__file__),
            weights=[file_hash(path) for path in templates],old_joint=js.OLD,
            selection='min max((M-M_B1)/.05, (Dref-D)*100/.10), earliest; FP32 full natural VAL',
            schedule='new AdamW, backbone/EF 1e-5, segmentation head 3e-5, task scales 4/.08'))
        if smoke:
            probe(experiment(cfg),dest)
            gc.collect()
            torch.cuda.empty_cache()
        execute(cfg,only=['JS1'])
        if smoke:
            mark_done(dest,['protocol.json','probe.json'])
            return
        endpoint(cfg,templates,dest)


if __name__=='__main__':
    main()
