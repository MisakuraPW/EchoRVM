"""JV: joint optimization of one centered spatial redistribution vector."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jv as jv, ar_joint_stream as js, ar_jc
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jc as jc, run_ar_je as je, run_ar_joint_stream as parent
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = parent.FS/'outputs_ar_jv'
JC = jc.ROOT/'result/ar_jc_20261218'


def plan(tag,smoke):
    cfg,p,path = jc.plan(tag,smoke)
    if not verify_done(JC) or read(JC/'TEST_LOCK.json')['sha256']!=p['reference']['JE']['sha256']:
        raise ValueError('JC has not sealed this JE')
    v = read(jc.ja.JE/'val.json')
    ref = dict(instant=v['prefix_cohorts']['128']['all']['M']['JE'],
               dice_mean=v['frozen_seg_metrics']['dice_mean'])
    protocol = dict(source='JOD+JE',sha256=p['parent'],reference=p['reference'],
        seal=file_hash(JC/'DONE.json'),base_signature=read(JC/'protocol.json')['model'],
        code=[file_hash(k) for k in (__file__,js.__file__,jv.__file__,je.je.__file__,ar_jc.__file__)],
        anchor=cfg['stages'][0]['anchor'],ref=ref,smoke=smoke,seed=42,batch=16,
        optimizer='AdamW z384 only lr .003 wd .01 clip1; bf16 backbone, fp32 gate and JE',
        objective='same JS1 patient weights; smallest max((M-M0)/.03,(D0-D)*100/.03); earliest tie',
        epochs=1 if smoke else 8,patience=3,gate='centered tanh cross output, segment std >= .01 descriptive',
        selection='VAL: M or D improves .03 with other loss <=.02 pp; J<=1; first/high<=+.05 low<=+.10; <=110% latency and faster than dual')
    return cfg,protocol,path


def optimizer(z):
    return torch.optim.AdamW([z],lr=.003,weight_decay=.01)


def check_frozen(net,gate,protocol):
    if any(m.training for m in net.modules()) or any(
            p is not gate.z and (p.grad is not None or p.requires_grad) for p in net.parameters()):
        raise ValueError('Unfrozen parameter or training mode')
    net.backbone.feature_fusion = gate.block
    try:
        if je.signature(net)!=protocol['base_signature']:
            raise ValueError('Frozen source changed')
    finally:
        net.backbone.feature_fusion = gate


def probe(net,gate,data):
    i = next(i for i,(_,t,n,_) in enumerate(data.records)
             if t and max(t)>=16 and data.labels[i] is not None and n>=80)
    s = data[i]
    with torch.no_grad():
        net.backbone.feature_fusion = gate.block
        p,m = jv.stream(net,[s])
        net.backbone.feature_fusion = gate
        q,b = jv.stream(net,[s])
        if not torch.equal(p[0],q[0]) or not torch.equal(m,b):
            raise ValueError('Zero initialization mismatch')
    out = jv.stream(net,[s],recompute=True)
    e,d = js.parts([s],*out)
    grads = [float(torch.autograd.grad(loss,gate.z,retain_graph=True)[0].norm()) for loss in (e,d)]
    if not all(np.isfinite(g) and g>0 for g in grads):
        raise ValueError(('Broken path',grads))
    opt = optimizer(gate.z)
    (e/4+d/.08).backward()
    opt.step()
    with torch.no_grad():
        one = jv.stream(net,[s])[0][0]
        short = dict(s,video=s['video'][:64],nframes=64,targets=())
        two = jv.stream(net,[data[(i+1)%len(data)],short])[0][1]
        torch.testing.assert_close(one[:1],two,atol=.001,rtol=0)
        norm = float(gate.z.norm())
        if not np.isfinite(norm) or norm<=0:
            raise ValueError('No update')
        gate.z.zero_()
        opt.zero_grad(set_to_none=True)
    return dict(zero_exact=True,ef_grad=grads[0],seg_grad=grads[1],update_norm=norm,
                prefix_error=float((one[0]-two[0]).abs()))


def tune(net,gate,data,smoke):
    batch = [data[i] for i in range(16)]
    speeds = {}
    for micro in ([2] if smoke else [2,4,8,16]):
        try:
            for _ in range(2):
                gate.z.grad = None
                torch.cuda.synchronize()
                t = time.perf_counter()
                loss = jv.accumulate(net,batch,micro)
                torch.cuda.synchronize()
                seconds = time.perf_counter()-t
            if not torch.isfinite(loss) or not torch.isfinite(gate.z.grad).all():
                raise ValueError('Nonfinite probe')
            speeds[str(micro)] = 16/seconds
            print('micro',micro,speeds,flush=True)
        except torch.cuda.OutOfMemoryError:
            if not speeds:
                raise
            break
    gate.z.grad = None
    torch.cuda.empty_cache()
    return dict(micro=int(max(speeds,key=speeds.get)),cases_s=speeds)


def loader(data,batches,workers):
    return torch.utils.data.DataLoader(data,batch_sampler=batches,num_workers=workers,
              collate_fn=list,pin_memory=True)


@torch.no_grad()
def evaluate(net,data,anchor,label,monitor=None):
    t = time.perf_counter()
    order = sorted(range(len(data)),key=lambda i:data.records[i][2])
    batches = [order[i:i+8] for i in range(0,len(order),8)]
    rows = []
    if monitor is not None:
        monitor.monitor = []
    for k,batch in enumerate(loader(data,batches,2)):
        rows.extend(js.rows_for(batch,*jv.stream(net,batch,dense=True)))
        if k%40==0:
            print(label,k+1,len(batches),round(time.perf_counter()-t,1),flush=True)
    if monitor is not None:
        values = torch.cat(monitor.monitor).numpy()
        monitor.monitor = None
        if abs(values[:,0]-1).max()>1e-5 or not np.isfinite(values).all():
            raise ValueError('Uncentered gate')
        np.testing.assert_allclose(values[:,1]**2,values[:,3:].sum(1),atol=1e-7)
        csv_rows(label/'val_gate.csv',[dict(sequence=i,mean=float(m),std=float(s),max_delta=float(a),
                  vt=float(t),vs=float(b),vi=float(c)) for i,(m,s,a,t,b,c) in enumerate(values)])
        write_json(label/'gates.json',dict(n=len(values),mean=float(values[:,0].mean()),
                  std_mean=float(values[:,1].mean()),fraction_std_ge_01=float((values[:,1]>=.01).mean())))
    stats = js.reduce(rows,anchor)[0]
    counts = data.stats()
    if (stats['source_frames'],stats['patients'],stats['ef128'],sum(r['view']=='ef' for r in rows))!=(
            counts['targets'],counts['seg'],counts['ef128'],counts['ef']):
        raise ValueError('Population mismatch')
    return stats,rows


def fit(net,gate,exp,dest,ckpt,protocol,micro):
    z = gate.z
    opt = optimizer(z)
    history = []
    last = ckpt/'last.pt'
    best_z = None
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=False)
        if state['protocol']!=protocol or state['micro']!=micro:
            raise ValueError('Resume configuration mismatch')
        with torch.no_grad():
            z.copy_(state['z'])
        opt.load_state_dict(state['optimizer'])
        history,best_z = state['history'],state['best_z']
    def best():
        return min(history,key=lambda h:h['score'])
    tr = exp.train
    for epoch in range(len(history)+1,protocol['epochs']+1):
        if history and len(history)-best()['epoch']>=protocol['patience']:
            break
        tr.set_epoch(epoch)
        batches = js.UpdateBatchSampler(len(tr),16,16,42,epoch)
        start = time.perf_counter()
        total,seen,steps,targets,ef,reads = 0.,0,0,0,0,0
        ids = set()
        torch.cuda.reset_peak_memory_stats()
        for batch in loader(tr,batches,2):
            opt.zero_grad(set_to_none=True)
            loss = jv.accumulate(net,batch,micro)
            norm = torch.nn.utils.clip_grad_norm_([z],1.,error_if_nonfinite=True)
            if not torch.isfinite(loss):
                raise ValueError('Invalid loss')
            if z.grad is not None:
                opt.step()
                steps += 1
            total += float(loss)*len(batch)
            seen += len(batch)
            for s in batch:
                ids.add(int(s['sample_id']))
                targets += len(s['targets'])
                if s['ef'] is not None:
                    ef += 1
                    reads += min(s['nframes']//16,8)-3
            if steps==1 or steps%25==0 or seen==len(tr):
                elapsed = time.perf_counter()-start
                print('JV',epoch,steps,seen,len(tr),'loss',round(total/seen,5),'grad',float(norm),
                      'norm',float(z.norm()),'cases/s',round(seen/elapsed,3),'ETA',round((len(tr)-seen)*elapsed/seen),flush=True)
        duration = time.perf_counter()-start
        if (seen!=len(tr) or ids!=set(range(seen)) or targets!=tr.stats()['targets'] or ef!=tr.stats()['ef']
                or not steps or not torch.isfinite(z).all() or not z.norm()):
            raise ValueError('Invalid training coverage or update')
        stats,_ = evaluate(net,exp.val,protocol['anchor'],'val')
        score = jv.criterion(stats,protocol['ref'])
        if not np.isfinite(score):
            raise ValueError('Invalid validation score')
        row = dict(epoch=epoch,train_loss=total/seen,score=score,norm=float(z.norm()),steps=steps,targets=targets,
                   cases=seen,ef=ef,reads=reads,train_s=duration,val_s=time.perf_counter()-start-duration,
                   peak=torch.cuda.max_memory_allocated(),**stats)
        history.append(row)
        if best() is row:
            best_z = z.detach().cpu().clone()
        check_frozen(net,gate,protocol)
        atomic_torch_save(dict(z=z.detach().cpu(),best_z=best_z,protocol=protocol,micro=micro,
                               optimizer=opt.state_dict(),history=history),last)
        csv_rows(dest/'metrics.csv',history)
        print('epoch',epoch,'M',stats['instant'],'D',stats['dice_mean'],'score',score,'best',best()['epoch'],
              'train_s',duration,'val_s',row['val_s'],flush=True)
    csv_rows(dest/'metrics.csv',history)
    export = ckpt/'JV.pt'
    if not export.exists():
        atomic_torch_save(dict(z=best_z,epoch=best()['epoch'],JE=protocol['reference']['JE']['sha256'],
                               JOD=protocol['sha256']),export)
    chosen = torch.load(export,map_location='cpu',weights_only=False)
    if (chosen['epoch']!=best()['epoch'] or not torch.equal(chosen['z'],best_z)
            or chosen['JE']!=protocol['reference']['JE']['sha256'] or chosen['JOD']!=protocol['sha256']):
        raise ValueError('Exported model mismatch')
    with torch.no_grad():
        z.copy_(best_z)
    return dict(epoch=best()['epoch'],score=best()['score'],sha256=file_hash(export),
                JE=chosen['JE'],JOD=chosen['JOD'])


@torch.no_grad()
def timing(net,gate,templates,x):
    dual = [m.eval().cuda() for m in parent.independent(templates)]
    times = {k:[] for k in ('dual','JE','JV')}
    live = {}
    for rep in range(23):
        order = list(times)
        for key in order[rep%3:]+order[:rep%3]:
            if key=='dual':
                ms,memory = parent.timed_stream(dual,x)
            else:
                net.backbone.feature_fusion = gate if key=='JV' else gate.block
                memory,ms = je.dense(net,net.ef,True,x)
            if rep>=3:
                times[key].append(ms)
                live[key] = memory
    net.backbone.feature_fusion = gate
    return {k:je.summarize_times(ms,live[k]) for k,ms in times.items()}


def compare(reference,candidate,data,dest,split):
    a,b = reference,candidate
    seg = lambda rows:[r for r in rows if r['view']=='seg']
    frames,scores = parent.segment_pairs(seg(a),seg(b))
    def ef(rows):
        return {r['patient']:r for r in rows if r['view']=='ef'}
    old,new = ef(a),ef(b)
    keys = sorted(old)
    if old.keys()!=new.keys() or len(old)!=data.stats()['ef']:
        raise ValueError('EF pairing failed')
    count = {c['patient']:c['frames'] for c in data.cases}
    lengths = np.array([count[k] for k in keys])
    target = np.array([old[k]['target'] for k in keys])
    y = {name:np.full((len(keys),max(9,int(lengths.max())//16-3)),np.nan) for name in ('JE','JV')}
    rows = []
    for i,k in enumerate(keys):
        if old[k]['target']!=new[k]['target']:
            raise ValueError('Changed EF label')
        for name,src in [('JE',old),('JV',new)]:
            y[name][i,:lengths[i]//16-3] = src[k]['readings']
        if split=='val':
            for j in range(lengths[i]//16-3):
                rows.append(dict(case=parent.opaque(k),nframes=int(lengths[i]),end=64+j*16,target=float(target[i]),
                                 JE=float(y['JE'][i,j]),JV=float(y['JV'][i,j])))
    full = ar_jc.full_video(y,target,lengths,je.paired,('JE','JV'))
    groups = {str(t):je.groups(dict(y,parent=y['JE']),target,t,[('JV','JE')]) for t in [128,192]}
    if split=='val':
        archive = jc.archived()
        replay = {(r['case'],r['end']):r for r in rows if r['end']<=256}
        if replay.keys()!=archive.keys() or any(abs(r['JE']-archive[k][0])>.001 or
                abs(r['target']-archive[k][2])>1e-5 or r['nframes']!=archive[k][3] for k,r in replay.items()):
            raise ValueError('JE replay differs from sealed VAL')
        csv_rows(dest/'val_ef.csv',rows)
        csv_rows(dest/'val_seg.csv',frames)
    return dict(full_video=full,prefix_cohorts=groups,seg=scores,seg_keys={'S0':'JE','S1':'JV'},
                bootstrap='paired patients 5000 percentile 95%',parent_column='JE')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=safe_name)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,p,path = plan(args.tag,smoke)
    print('JV',p,flush=True)
    if args.action=='plan':
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        exp = parent.experiment(cfg)
        net = exp.model.cuda()
        je.jod.jo.load_net(net,path)
        net.requires_grad_(False)
        net.ef = jc.ja.reference(net,'JE',p)
        net.eval()
        if net.backbone.read_after_block!=6 or net.backbone.memory_slots!=1:
            raise ValueError('Not A-R')
        gate = jv.SpatialRead(net.backbone.feature_fusion).eval()
        net.backbone.feature_fusion = gate
        check_frozen(net,gate,p)
        p.update(train=exp.train.stats(),val=exp.val.stats(),train_hash=exp.metadata['train_hash'],
                 val_hash=exp.metadata['val_hash'])
        if not smoke and len(exp.train)!=7465:
            raise ValueError('Wrong TRAIN union')
        # Normalize tuple/integer dict keys exactly as persisted for resume checks.
        p = json.loads(json.dumps(p))
        lock_selection(dest/'protocol.json',p)
        exp.train.set_epoch(1)
        checks = probe(net,gate,exp.train)
        check_frozen(net,gate,p)
        print('probe',checks,flush=True)
        runtime = dest/'runtime.json'
        if not runtime.exists():
            write_json(runtime,dict(checks=checks,**tune(net,gate,exp.train,smoke)))
        opts = read(runtime)
        baseline,old = evaluate(net,exp.val,p['anchor'],'zero')
        if not smoke and (abs(baseline['instant']-p['ref']['instant'])>.001 or
                          abs(baseline['dice_mean']-p['ref']['dice_mean'])>1e-5):
            raise ValueError(('Wrong zero replay',baseline,p['ref']))
        print('base',baseline,flush=True)
        lock = fit(net,gate,exp,dest,ckpt,p,opts['micro'])
        names = ['protocol.json','metrics.csv','runtime.json']
        check_frozen(net,gate,p)
        if smoke:
            mark_done(dest,names)
            return
        lock_selection(dest/'TEST_LOCK.json',lock)
        stats,rows = evaluate(net,exp.val,p['anchor'],dest,gate)
        if abs(jv.criterion(stats,p['ref'])-lock['score'])>1e-5:
            raise ValueError('Locked VAL replay')
        val = compare(old,rows,exp.val,dest,'val')
        write_json(dest/'val.json',dict(reference=baseline,metrics=stats,**val))
        if not (dest/'timing.json').exists():
            video = next(c for c in exp.train.cases if c['frames']>=128)
            times = timing(net,gate,parent.plan(args.tag,False)[1],parent.frames(video,0,128)[None].cuda())
            write_json(dest/'timing.json',times)
        times = {k:v['all_ms'][0] for k,v in read(dest/'timing.json').items()}
        decision = jv.decision(stats,p['ref'],val['prefix_cohorts']['128'],times)
        lock_selection(dest/'decision.json',decision)
        print('VAL',stats,decision,flush=True)
        test = parent.heldout(cfg,exp)
        net.backbone.feature_fusion = gate.block
        base_test,old = evaluate(net,test,p['anchor'],'test JE')
        net.backbone.feature_fusion = gate
        result,rows = evaluate(net,test,p['anchor'],'test JV')
        report = compare(old,rows,test,dest,'test')
        write_json(dest/'test.json',dict(reference=base_test,metrics=result,**report))
        print('TEST',result,flush=True)
        check_frozen(net,gate,p)
        mark_done(dest,names+['TEST_LOCK.json','timing.json','val.json','test.json','decision.json',
                              'val_gate.csv','gates.json','val_seg.csv','val_ef.csv'])


if __name__=='__main__':
    main()
