"""JN: fit a single shared redundancy discount with C0, compare against locked JR."""
import argparse
import copy
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from research_pipeline import ar_jm, ar_je, ar_jc, ar_joint_stream as js
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_je as je, run_ar_jm as jm, run_ar_jr as jr, run_ar_jq as jq
from tools.run_patch8_stage_a import read,lock_selection

ROOT = je.parent.FS/'outputs_ar_jn'
JR = jr.ROOT/'result/ar_jr_20261218'


def attach(head):
    head.register_parameter('rho_logit',torch.nn.Parameter(head.project.weight.new_tensor(-math.log(9))))
    return head


def decision(full,groups):
    def diff(row):
        return row['JN']-row['JR']
    delta = {k:full['JN'][k]['mae']-full['JR'][k]['mae'] for k in ('instant','last_real','mean_all')}
    delta['M'] = diff(groups['all']['M'])
    low = diff(groups['under50']['M'])
    ok = min(delta[k] for k in ('M','instant','last_real'))<=-.03 and max(delta.values())<=.01 and low<=.10
    return dict(split='val',candidate=ok,delta=delta,under50_M=low)


def plan(tag,smoke):
    cfg,_,p,_,path = je.plan(tag,smoke)
    bundle = jr.ROOT/'ckpt'/JR.name/'JR.pt'
    lock = read(JR/'TEST_LOCK.json')
    if (not verify_done(JR) or not read(JR/'decision.json')['candidate'] or
            not verify_done(jr.JA) or lock['JM']['JOD']!=p['sha256'] or
            lock['JA']!=read(jr.JA/'TEST_LOCK.json')['JA'] or
            file_hash(bundle)!=lock['JR'] or lock['JR']!='93551b07546033b328f90ce8c53e6cc976124d1b0cca20a96b356a1c605c5112'):
        raise ValueError('Incorrect JOD or JR')
    for k in ('strong','JE'):
        p.pop(k)
    p.update(JR=lock,seal=file_hash(JR/'DONE.json'),rho_lr=.01,
             lengths='TRAIN 64..192 VAL select 128; score all complete L16 prefixes from 64',
             training=p['training']+' + sigmoid logit initialized at rho=.1 wd0; discount only on read',
             gate='VAL M128/instant/last any gain >=.03; all three and mean_all <=+.01; under50 M <=+.10')
    p['code'].extend(file_hash(f) for f in (__file__,ar_jc.__file__,ar_jm.__file__,jm.__file__,jq.__file__))
    return cfg,p,path,bundle


def fit(net,tr,va,cfg,p,dest,ckpt):
    aug,per_frame,preset = je.build_echo_augment_config(cfg['data']['seg_recipe']['data']['augmentation'],112)
    if per_frame or preset!=read(jr.JA/'protocol.json')['augmentation']:
        raise ValueError('Incoherent augmentation')
    views = [je.Prefix(tr,192),je.Prefix(tr,192,aug)]
    runtime = je.tune(net,views[0])
    write_json(dest/'runtime.json',runtime)
    print('tune',runtime,flush=True)
    val = je.extract(net,[je.Prefix(va,128)],runtime,'val')
    train = je.extract(net,views,runtime,'train')
    original = read(jr.JA/'baseline.json')['train']
    if not p['smoke'] and any(train['info'][k]!=original[k] for k in ('n','real_clips','reads','views','bytes')):
        raise ValueError('JA training exposure mismatch')
    start = torch.nn.Module()
    start.ef = attach(copy.deepcopy(net.ef))
    sample = train['tokens'][:16,0].cuda()
    loss = ar_je.patient_loss(start.ef,sample,train['lengths'][:16],train['target'][:16],True)
    grad = float(torch.autograd.grad(loss,start.ef.rho_logit)[0])
    if not np.isfinite(grad) or grad==0:
        raise ValueError('No real redundancy gradient')
    print('rho logit gradient',grad,flush=True)
    write_json(dest/'baseline.json',dict(train=train['info'],val=val['info'],gradient=grad))
    trained,lock = je.fit(start,train,val,'JN',dest,ckpt,p)
    if torch.equal(start.ef.rho_logit,trained.rho_logit):
        raise ValueError('Unchanged rho')
    return trained,lock


@torch.no_grad()
def timing(net,head,x):
    other = copy.deepcopy(net)
    other.ef = copy.deepcopy(head)
    times = {'JR':[],'JN':[]}
    for i in range(23):
        order = [('JR',net),('JN',other)]
        for name,m in (order[::-1] if i%2 else order):
            trace,mem = jm.measure([m],x,name)
            if mem[-1]!=7940:
                raise ValueError('Unbounded memory')
            if i>=3:
                times[name].append(trace)
    return {k:je.summarize_times(t,mem) for k,t in times.items()}


def replay(table,seg,smoke):
    expected = {(r['case'],int(r['end'])):r for r in jm.table(JR/'val_ef.csv')}
    diffs = []
    for r in table:
        old = expected.pop((r['case'],r['end']))
        if int(old['nframes'])!=r['nframes'] or abs(float(old['target'])-r['target'])>1e-5:
            raise ValueError('Different cases')
        diffs.append(abs(float(old['JR'])-r['JR']))
    masks = {(r['case'],int(r['f'])):r for r in jm.table(JR/'val_seg.csv')}
    for r in seg:
        old = masks.pop((jm.opaque(r['patient']),int(r['source_frame'])))
        for a,b in [('tp','intersection'),('p','predicted_pixels'),('t','target_pixels')]:
            if int(old[a])!=int(r[b]):
                raise ValueError('Mask counts changed')
    if (not smoke and (expected or masks)) or not np.isfinite(diffs).all() or max(diffs)>1e-4:
        raise ValueError('JR replay mismatch')
    return dict(max_abs_pp=max(diffs),reads=len(diffs),masks=len(seg))


@torch.no_grad()
def evaluate(net,head,data,anchor,dest,split,lock,smoke):
    rows,reads,mass = [],[],{}
    def record(n,recent,old):
        share = torch.zeros_like(recent.mass) if old is None else torch.sigmoid(old.mass-recent.mass)
        mass.setdefault(n,[]).append(share.flatten().cpu())
    if split=='val':
        head.record_mass = record
        net.ef.record_mass = record
    start = time.perf_counter()
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        a,m,b = ar_jm.packed(net,batch,alt_head=head)
        rows.extend(js.rows_for(batch,a,m))
        for s,x,y in zip(batch,a,b,strict=True):
            if s['ef'] is not None:
                reads.append((jm.opaque(s['patient']),s['nframes'],s['ef'],x.tolist(),y.tolist()))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(batch),len(data),round(time.perf_counter()-start,1),flush=True)
    stats = js.reduce(rows,anchor)[0]
    if (len(reads),stats['patients'],stats['source_frames'])!=(data.stats()['ef'],data.stats()['seg'],data.stats()['targets']):
        raise ValueError('Coverage mismatch')
    lengths = np.asarray([r[1] for r in reads])
    target = np.asarray([r[2] for r in reads])
    y = {k:np.full((len(reads),max(13,int(lengths.max())//16-3)),np.nan) for k in ('JR','JN')}
    table = []
    for i,(case,n,label,a,b) in enumerate(reads):
        for k,values in zip(y,(a,b)):
            y[k][i,:n//16-3] = values
        if split=='val':
            table.extend(dict(case=case,nframes=n,target=label,end=64+16*t,JR=u,JN=v)
                         for t,(u,v) in enumerate(zip(a,b,strict=True)))
    full = ar_jc.full_video(y,target,lengths,je.paired,('JR','JN'))
    groups = {str(t):je.groups(dict(y,parent=y['JR']),target,t,[('JN','JR')]) for t in (128,192,256)}
    report = dict(full_video=full,prefix_cohorts=groups,shared_seg={k:v for k,v in stats.items()
                  if k.startswith('dice') or k in ('patients','source_frames')},
                  rho=float(head.rho_logit.sigmoid()),coverage=data.stats(),seconds=time.perf_counter()-start)
    if split=='val':
        del head.record_mass,net.ef.record_mass
        report['replay'] = replay(table,[r for r in rows if r['view']=='seg'],smoke)
        shares = []
        for n,chunks in sorted(mass.items()):
            for k,idx in [('JR',0),('JN',1)]:
                z = torch.cat(chunks[idx::2]).numpy()
                shares.append(dict(arm=k,end=64+16*n,retired=n,count=len(z),mean=float(z.mean()),
                                   p10=np.percentile(z,10),median=np.median(z),p90=np.percentile(z,90)))
        csv_rows(dest/'mass.csv',shares)
        if not smoke:
            if abs(groups['128']['all']['M']['JN']-lock['M'])>1e-4:
                raise ValueError('JN did not replay')
            csv_rows(dest/'val_ef.csv',table)
            lock_selection(dest/'decision.json',decision(full['all'],groups['128']))
    write_json(dest/(split+'.json'),report)
    print(split,full['all'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,p,path,bundle = plan(args.tag,smoke)
    if args.action=='plan':
        print(p)
        return
    tag = args.tag+('_smoke' if smoke else '')
    ckpt,dest = ROOT/'ckpt'/tag,ROOT/'result'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        exp = jm.experiment(cfg)
        net = exp.model.cuda().eval().requires_grad_(False)
        je.jod.jo.load_net(net,path)
        manifest_path = cfg['data']['ef_recipe']['data']['manifest']
        manifest = je._load_manifest(manifest_path)
        tr,va = [manifest[k][:32 if smoke else None] for k in ('train','val')]
        p.update(frozen=je.signature(net),manifest=file_hash(manifest_path))
        source = read(jr.JA/'protocol.json')
        if ('test' in manifest or len({c['patient'] for c in tr+va})!=len(tr)+len(va) or
                p['frozen']!=source['frozen'] or p['manifest']!=source['manifest']):
            raise ValueError('Not the original JA data and source')
        lock_selection(dest/'protocol.json',p)
        lock = dest/'TEST_LOCK.json'
        if lock.exists():
            selected = read(lock)['JN']
            if file_hash(ckpt/'JN.pt')!=selected['sha256']:
                raise ValueError('Locked checkpoint changed')
            head = attach(copy.deepcopy(net.ef)).eval().requires_grad_(False)
            head.load_state_dict(torch.load(ckpt/'JN.pt',map_location='cpu',weights_only=False)['head'])
        else:
            head,selected = fit(net,tr,va,cfg,p,dest,ckpt)
        if je.signature(net)!=p['frozen'] or any(v.grad is not None for v in net.parameters()):
            raise ValueError('JOD changed')
        net.cpu()
        stream = ar_jm.load(bundle,'cuda')
        frozen = je.signature(stream)
        x = jm.frames(next(c for c in manifest['train'] if c['frames']>=192),0,192)[None].cuda()
        write_json(dest/'mirror.json',jq.mirror(stream,head,x))
        names = ['protocol.json','baseline.json','mirror.json','runtime.json','JN.csv','mass.csv','val.json']
        anchor = cfg['stages'][0]['anchor']
        if not smoke:
            lock_selection(lock,dict(JR=p['JR'],JN=selected))
            if not (dest/'timing.json').exists():
                write_json(dest/'timing.json',timing(stream,head,x[:,:128]))
            names += ['timing.json','TEST_LOCK.json','test.json','decision.json','val_ef.csv']
        if not (dest/'val.json').exists():
            evaluate(stream,head,exp.val,anchor,dest,'val',selected,smoke)
        if not smoke and not (dest/'test.json').exists():
            evaluate(stream,head,jm.heldout(cfg,exp),anchor,dest,'test',selected,False)
        if frozen!=je.signature(stream):
            raise ValueError('Deployment drift')
        mark_done(dest,names)


if __name__=='__main__':
    main()
