"""E1 earlier reports. Fit one model from SSL400, never from supervised weights."""
import argparse
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from research_pipeline.artifacts import file_hash, layout, mark_done, run_lock, verify_done, write_json
from research_pipeline.cli import configure,execute
from research_pipeline.config import safe_name,validate,stage_config
from research_pipeline.engine import build_experiment,csv_rows
from research_pipeline.ar_rolling_query import QueryTask
from tools.ar_rolling_endpoint import rolling_metrics
from tools.ar_rolling_stats import read_table, compare_rows, paired
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_ar_balance import score_standard
from tools.run_ar_ef_pairing import dataset
from tools.run_ar_ef_geometry import locked_windows
from tools.run_ar_rolling import model,frames,opaque,trajectory,ROOT,FS
from tools.run_ar_rolling_ft import plan,SSL
from tools.run_patch8_stage_a import read,lock_selection,verify_inputs
from utils.final_temporal_data import build_manifest

SCORE = '0.125*(MAE32+MAE48)+0.75*MAE(mean64:16:128)'


def choose_parent(b,q):
    def values(report,k):
        r = report[k]['128']['continuous']
        return [r['mae_first_five'],r['mae_instant_2_5'],r['mae_by_read'][0],
                report['standard']['single'][k]['mae_pp']]
    ds = np.subtract(values(q,'B2Q'),values(b,'B1')).round(10)
    if not np.isfinite(ds).all():
        raise ValueError('Missing development measurements')
    return dict(split='val',parent='B2Q' if ds[:2].min()<=-.05 and ds.max()<=.05 else 'B1',
                query_minus_b1=dict(zip(('mean5','instant','first','standard'),ds.tolist())))


def preflight(args):
    if len({args.b1,args.query,args.tag})!=3:
        raise ValueError('Use three separate tags')
    reports,hashes = [],{}
    for t,arm in [(args.b1,'B1'),(args.query,'B2Q')]:
        here = ROOT/'result'/t/'rolling'
        s = here/'val/summary.json'
        if file_hash(s)!=read(here/'DONE.json')['val/summary.json']:
            raise ValueError('VAL not sealed')
        r = read(s)
        if r[arm]['128']['n']!=1131 or r['standard']['single'][arm]['patients']!=1279:
            raise ValueError('Mismatch in parent cohorts')
        if arm=='B2Q' and read(here/'protocol.json')['reference']!=args.b1:
            raise ValueError('Query not paired to matching B1')
        reports.append(r)
        hashes[t] = file_hash(s)
    decision = choose_parent(*reports)
    decision.update(val_sha256=hashes,selection=SCORE)
    return decision


def probe(cfg,source,dest):
    settings = stage_config(cfg,cfg['stages'][0])
    configure(settings)
    device = torch.device('cuda')
    exp = build_experiment(settings,source,device)
    net = exp.model.train()
    row = exp.calibration_samples(1)[0]
    assert torch.equal(row['frame_indices'].diff(),torch.ones(127,dtype=torch.long))
    x = row['video'][None].to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg['training']['lr'])
    exp.loss([row]).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    net.eval()
    with torch.no_grad():
        trace = trajectory(net,x,early=True)
        for t in (32,48,64):
            own = trajectory(net,x[:,:t],early=True)
            torch.testing.assert_close(trace[:,:t//16-1],own,rtol=0,atol=.0001)
        torch.testing.assert_close(trace[:,2:],trajectory(net,x),rtol=0,atol=.0001)
        short = dict(row,video=row['video'][:64])
        e = (trace-row['target'].item()).abs()[0]
        w = getattr(exp,'weight',.25)
        expected = w*e[:2].mean()+(1-w)*(e[2]+e[2:].mean())/2
        torch.testing.assert_close(exp.loss([short,row]),expected,rtol=0,atol=.001)
    x.requires_grad_(True)
    norms = {}
    for t in (32,48,128):
        net.zero_grad(set_to_none=True)
        x.grad = None
        y = trajectory(net,x,early=True)[:,t//16-2]
        (y-row['target'].item()).abs().sum().backward()
        if x.grad[:,t:].count_nonzero():
            raise ValueError('Future input affected an early output')
        norms[str(t)] = dict(first_clip=float(x.grad[:,:16].norm()),
                             head=float(net.head.project.weight.grad.norm()),
                             reader=sum(float(p.grad.norm()) for p in net.backbone.feature_fusion.parameters()
                                        if p.grad is not None))
        if hasattr(net,'query'):
            norms[str(t)]['query'] = float(net.query.weight.grad.norm())
        if not all(0<v<float('inf') for v in norms[str(t)].values()):
            raise ValueError(norms)
    write_json(dest/'probe.json',dict(gradients=norms,causality=True,mixed_lengths=True))
    print(settings['stage']['id'],'causal smoke',norms,flush=True)


def prefix_pairs(rows,candidate='E1'):
    result = []
    for group,lo,hi in [('all',-np.inf,np.inf),('under40',-np.inf,40),('40to50',40,50),('50plus',50,np.inf)]:
        cohort = [r for r in rows if lo<=r['target']<hi]
        if not cohort:
            continue
        y = np.array([r['target'] for r in cohort])
        for t in (32,48,64):
            a,b = [np.array([r[f'{key}_{t}'] for r in cohort])-y for key in (candidate,'parent')]
            for measure,values in zip(('mae','bias'),paired(np.stack([abs(a),a],1),np.stack([abs(b),b],1))):
                v,w,d,left,right = values
                result.append(dict(group=group,n=len(y),end=t,measure=measure,**{candidate:v},parent=w,
                                   delta=d,lo=left,hi=right))
    return result


def timer(nets,x):
    clocks = {k:[] for k in nets}
    for i in range(-3,12):
        for k in (list(nets) if i%2 else list(reversed(nets))):
            items = []
            trajectory(nets[k],x[:1,:64],clock=items,early=k!='parent')
            if i>=0:
                clocks[k].append(items[0]['ms'])
    return {k:dict(first_frames=32 if k!='parent' else 64,p50_p95_ms=np.percentile(v,[50,95]).tolist())
            for k,v in clocks.items()}


def collect(nets,cases,here,reference,candidate='E1'):
    if verify_done(here):
        return read(here/'summary.json')
    here.mkdir(parents=True,exist_ok=True)
    warm,rows = [],[]
    old = {r['case']:r for r in read_table(reference)}
    begin = time.perf_counter()
    differences = []
    for h in (64,128,192,256):
        cohort = [c for c in cases if min(c['frames']//64*64,256)==h]
        for i in range(0,len(cohort),8):
            batch = cohort[i:i+8]
            x = torch.stack([frames(c,0,h) for c in batch]).cuda()
            if not warm:
                latency = timer(nets,x)
            p = trajectory(nets['parent'],x[:,:64],early=True).tolist()
            # Independent W64 reads below are separate comparison observations.
            a = trajectory(nets[candidate],x,early=True).tolist()
            if h>=128:
                b = torch.cat([trajectory(nets[candidate],x[:,s:s+64]) for s in range(0,h-63,16)],1).tolist()
            for j,c in enumerate(batch):
                key = opaque(c['patient'])
                common = dict(case=key,target=c['ef'],fps=c['fps'])
                early = dict(common)
                for k,t in enumerate((32,48,64)):
                    early[f'parent_{t}'],early[f'{candidate}_{t}'] = p[j][k],a[j][k]
                warm.append(early)
                if h>=128:
                    differences.append(abs(float(old[key]['continuous_64'])-p[j][2]))
                    if abs(a[j][2]-b[j][0])>.0001:
                        raise ValueError('First mature read mismatch')
                    row = dict(common,horizon=h)
                    for k,t in enumerate(range(64,h+1,16)):
                        row[f'continuous_{t}'],row[f'reset_{t}'] = a[j][k+2],b[j][k]
                    rows.append(row)
            if i%64==0 or i+8>=len(cohort):
                info = dict(completed=len(warm),total=len(cases),seconds=time.perf_counter()-begin)
                write_json(here/'progress.json',info)
                print(here,info,flush=True)
    if len({r['case'] for r in warm})!=len(cases) or len(rows)!=len(old) or max(differences)>.001:
        raise ValueError('Prefix identity or sealed mature replay failed')
    fps = np.array([float(r['fps']) for r in warm if r['fps'] and float(r['fps'])>0])
    report = dict(n=len(warm),fps_valid=len(fps),saved_acquisition_seconds_p10_p50_p90=
        np.percentile(32/fps,[10,50,90]).tolist() if len(fps) else None,
        timing=latency,first_mature_parent_max_delta=max(differences))
    csv_rows(here/'prefix.csv',warm)
    csv_rows(here/'prefix_pairs.csv',prefix_pairs(warm,candidate))
    csv_rows(here/'paired.csv',rows)
    write_json(here/'summary.json',report)
    mark_done(here,['summary.json','prefix.csv','prefix_pairs.csv','paired.csv','progress.json'])
    return report


def endpoint(args,cfg,manifest,decision,ref,dest,*,candidate='E1',initial_sha=SSL,extra=None):
    arm = decision['parent']
    tag = args.b1 if arm=='B1' else args.query
    base = ROOT/'result'/tag/'rolling'
    selected = {name:locked_checkpoint(ROOT,t,k) for name,t,k in
                [(candidate,args.tag,candidate),('parent',tag,arm)]}
    d,summary,_,req = selected[candidate]
    if req['config']['stage']['early_parent']!=arm or req['config']['training']['monitor']!='val_loss':
        raise ValueError('Incompatible early run')
    with (d/'metrics.csv').open(encoding='utf-8-sig') as f:
        import csv
        records = list(csv.DictReader(f))
    if int(min(records,key=lambda r:float(r['val_selection_score']))['epoch'])!=summary['selected_epoch']:
        raise ValueError('Selected checkpoint is not the earliest best weighted score')
    stamps = {}
    for name,(directory,s,path,request) in selected.items():
        expected = initial_sha if name==candidate else SSL
        if verify_inputs(directory)['source']!=expected or s.get('smoke') or s.get('synthetic'):
            raise ValueError('Wrong supervised source')
        stamps[name] = file_hash(path)
    parent_lock = read(base/'TEST_LOCK.json')
    if stamps['parent']!=(parent_lock['checkpoints']['B1'] if arm=='B1' else parent_lock['weight']):
        raise ValueError('Parent is not locked')
    lock_selection(dest/'TEST_LOCK.json',dict(checkpoints=stamps,parent=arm,selection=SCORE,
        epoch=summary['selected_epoch'],precision='FP32',primary='MAE at 32 real frames'))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    nets = {}
    for name,(_,s,path,_) in selected.items():
        net = model(ref[2],'ef',torch.device('cuda'))
        if arm=='B2Q':
            net = QueryTask(net)
        state = torch.load(path,map_location='cpu',weights_only=False)
        if state['epoch']!=s['selected_epoch']:
            raise ValueError('Checkpoint epoch mismatch')
        net.load_state_dict(state['model'],strict=True)
        if candidate=='E2' and name==candidate:
            from research_pipeline.ar_early_adapt import bind
            bind(net,decision['age'])
        nets[name] = net.eval().requires_grad_(False)
    seed = cfg['data']['seed']
    dev = {r['patient'] for k in ('train','val') for r in manifest[k]}
    files = ['protocol.json','TEST_LOCK.json','results.json']
    if candidate=='E2':
        files.append('matched.json')
    results = {}
    for split,expected in [('val',1279),('test',1267)]:
        if split=='test':
            manifest = build_manifest(args.data_root,seed=seed,recent_frames=64,local_frames=16,
                                      max_prefix=0,splits=('test',))
            if (read(args.e0/'test_manifest_lock.json')['sha256']!=manifest['manifest_sha256']
                    or dev.intersection(c['patient'] for c in manifest[split])):
                raise ValueError('Wrong TEST population')
        data = dataset(manifest,split,seed)
        cases = sorted([data.cases[r['patient']] for r in data.records],key=lambda c:opaque(c['patient']))
        if len(cases)!=expected or not verify_done(base/split/arm):
            raise ValueError('Missing parent or cases')
        e0 = args.e0/('e0_'+split)
        if not verify_done(e0):
            raise ValueError('Incomplete E0')
        starts = locked_windows(e0,data)
        here = dest/split/candidate
        prior = base/split/arm
        with torch.inference_mode():
            prefix = collect(nets,cases,here,prior,candidate)
            standard = score_standard(nets[candidate],base/split/'standard',data,starts,dest/split/'standard',candidate,arm)
        result = dict(parent=arm,prefix=prefix,standard=standard,
                      rolling=rolling_metrics(here,[c for c in cases if c['frames']>=128]))
        x = read_table(here)
        for label,rows,mode in [(candidate+'_minus_parent_continuous',read_table(prior),'continuous'),
                               (candidate+'_continuous_minus_reset',x,'reset')]:
            csv_rows(dest/split/(label+'.csv'),compare_rows(x,rows,'continuous',mode))
            files.append(f'{split}/{label}.csv')
        if extra is not None:
            files.extend(extra(split,result,here))
        results[split] = result
        write_json(dest/split/'summary.json',result)
        files.extend([f'{split}/summary.json',f'{split}/{candidate}/DONE.json',f'{split}/standard/DONE.json'])
    write_json(dest/'results.json',results)
    mark_done(dest,files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',required=True,type=safe_name)
    p.add_argument('--b1',type=safe_name,default='ar_rolling_20261217')
    p.add_argument('--query',type=safe_name,default='ar_query_20261217')
    p.set_defaults(cpu=False,stage_a_root=FS/'outputs_cr_stage_a',stage_a_tag='patch8_stage_a_v1_AR',
                   root=ROOT,data_root=Path('/root/autodl-tmp/datasets/EchoNet-Dynamic'),
                   e0=FS/'outputs_ar_ef_pairing/result/ef_pair_20261125/ef_pairing')
    args = p.parse_args()
    decision = preflight(args)
    print(decision,flush=True)
    cfg,ref,manifest = plan(args)
    cfg['stages'][0].update(id='E1',early_parent=decision['parent'])
    cfg['adapter'] = 'research_pipeline.ar_early:build'
    cfg['training']['monitor'] = 'val_loss'
    cfg = validate(cfg)
    if args.action=='plan':
        return
    dest = layout(cfg)['result']/'rolling'
    with run_lock(dest):
        if verify_done(dest):
            return
        if shutil.disk_usage(ROOT).free<5*1024**3:
            raise OSError('Insufficient disk for E1')
        lock_selection(dest/'protocol.json',dict(config=cfg,ssl=SSL,decision=decision,code=file_hash(__file__),
            purpose='earliest causal EF 32, mature cost margin 0.05 pp',selection=SCORE))
        if args.action=='smoke':
            probe(cfg,ref[3]['source'],dest)
            torch.cuda.empty_cache()
        execute(cfg,only=['E1'])
        if args.action=='smoke':
            mark_done(dest,['protocol.json','probe.json'])
            return
        endpoint(args,cfg,manifest,decision,ref,dest)


if __name__=='__main__':
    main()
