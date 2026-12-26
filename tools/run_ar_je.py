"""JT and JE: same frozen shared encoder, same real prefixes, no new model parameters."""
import argparse
import copy
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_je as je
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_jod as jod
from tools import run_ar_joint_stream as parent
from tools.ar_rolling_stats import paired
from tools.run_ar_jg import signature
from tools.run_ar_rolling import opaque, frames
from tools.run_patch8_stage_a import read, lock_selection
from utils.augmentation import build_echo_augment_config
from utils.checkpoint import atomic_torch_save
from utils.final_temporal_data import _load_manifest, _rng, build_manifest

ROOT = parent.FS/'outputs_ar_je'
JOD = 'ar_jod_20261217'
JD = 'ar_jd_20261217'
ARMS = ('JT','JE')
SYSTEMS = ('parent','cumulative',*ARMS)


def retention(arm):
    return {'parent':False,'JT':False,'JE':True,'JA':'all','JQ':True,'JN':True}[arm]


def choose(jd,candidate,anchor):
    if candidate and (candidate['same'] and candidate['M']<=anchor['instant']+.05
                      and candidate['shared']<candidate['two'] and candidate['J']<jd['J']):
        return 'JOD'
    return 'JD'


def source_info(folder,arm,anchor):
    seals = read(folder/'DONE.json')
    for k in ['decision.json','timing.json','val.json','TEST_LOCK.json','protocol.json','val_ef.csv']:
        if file_hash(folder/k)!=seals[k]:
            raise ValueError('Unsealed '+arm)
    data = read(folder/'val.json')
    timing = read(folder/'timing.json')
    decision = read(folder/'decision.json')
    metrics = data['metrics']
    score = parent.js.score(metrics['instant'],metrics['dice_mean'],anchor)
    if abs(decision['J']-score)>1e-8 or metrics['ef128']!=1131:
        raise ValueError('Incorrect selection cohort')
    unchanged = (all(d['bitwise_equal'] for d in data['ef_check'].values())
                 if arm=='JOD' else data['ef_identical_to_JS1'])
    return dict(same=unchanged,M=metrics['instant'],J=score,shared=timing['shared']['all_ms'][0],
                two=timing['two']['all_ms'][0],sha256=read(folder/'TEST_LOCK.json')[arm]['sha256'])


def plan(tag,smoke):
    cfg,templates,p,_ = jod.plan(tag,smoke)
    anchor = p['anchor']
    options = dict(JD=source_info(jod.REF,'JD',anchor))
    if p['source']:
        options['JOD'] = source_info(jod.ROOT/'result'/JOD,'JOD',anchor)
    selected = choose(options['JD'],options.get('JOD'),anchor)
    base,tag0 = (jod.ROOT,JOD) if selected=='JOD' else (jod.prior.ROOT,JD)
    source = base/'ckpt'/tag0/'best.pt'
    folder = base/'result'/tag0
    if file_hash(source)!=options[selected]['sha256']:
        raise ValueError('Source mismatch')
    protocol = dict(source=selected,sha256=options[selected]['sha256'],options=options,smoke=smoke,
        code=[file_hash(__file__),file_hash(je.__file__)],
        lengths='real full L16 only, TRAIN to 192, selection to 128, report through 256',
        training='frozen FP32; train C0 only; two fixed alternating views; patient mean L1 pp, batch32 AdamW 1e-5 wd .01 norm1 seed42',
        select='earliest minimum VAL M (n=1131, MAE at 80/96/112/128); 16 epochs patience5',
        gate='M improves .03; first and mean5 loss <=.05; low/high losses <=.10/.05; faster than two models',
        strong='JE M improves .03 vs JT and cumulative, 128 MAE lower and matched late 144-192 MAE lower',
        JE='retire once oldest slot at its actual previous position; total historical mass divided by retired count')
    return cfg,templates,protocol,folder,source


class Prefix(torch.utils.data.Dataset):
    def __init__(self,cases,cap,aug=None):
        self.cases,self.aug = cases,aug
        self.lengths = [min(c['frames'],cap)//16 for c in cases]
        if min(self.lengths)<4:
            raise ValueError('Underlength EF case')

    def __len__(self):
        return len(self.cases)

    def __getitem__(self,i):
        c = self.cases[i]
        if Path(c['path']).stat().st_mtime_ns!=c['source_mtime_ns']:
            raise ValueError('Source changed')
        return frames(c,0,self.lengths[i]*16,self.aug,int(_rng(42,'JE',c['patient']).integers(2**32)))


def batches(lengths,batch):
    for n in sorted(set(lengths),reverse=True):
        group = [i for i,t in enumerate(lengths) if t==n]
        for j in range(0,len(group),batch):
            yield group[j:j+batch]


@torch.no_grad()
def encode(net,x):
    state,clips = None,[]
    for clip in x.split(16,1):
        out = net.backbone.stream_clip(clip,state)
        state = out['final_state']
        desc = out['frame_outputs'].mean(2)
        if hasattr(net,'pair_detail'):
            desc,_ = net.pair_detail(clip,out['features'],desc,[16]*len(clip))
        clips.append(desc)
    return torch.stack(clips,1)


@torch.no_grad()
def tune(net,data):
    x = data[data.lengths.index(max(data.lengths))][None].cuda()
    trials = []
    for b in (4,8,16):
        xb = x.expand(b,-1,-1,-1,-1).contiguous()
        torch.cuda.reset_peak_memory_stats()
        encode(net,xb)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(3):
            encode(net,xb)
        torch.cuda.synchronize()
        trials.append(dict(batch=b,cases_s=3*b/(time.perf_counter()-t),peak=torch.cuda.max_memory_allocated()))
    return dict(batch=max(trials,key=lambda r:r['cases_s'])['batch'],trials=trials)


@torch.no_grad()
def extract(net,sets,runtime,name):
    start = time.perf_counter()
    data = sets[0]
    n = len(data)
    storage = torch.zeros(n,len(sets),max(data.lengths),16,384,device='cpu')
    order = list(batches(data.lengths,runtime['batch']))
    for view,ds in enumerate(sets):
        if ds.lengths!=data.lengths or ds.cases is not data.cases:
            raise ValueError('Different source order')
        loader = torch.utils.data.DataLoader(ds,batch_sampler=order,num_workers=2,prefetch_factor=1)
        count = 0
        for j,(idx,x) in enumerate(zip(order,loader,strict=True)):
            z = encode(net,x.cuda()).cpu()
            if not torch.isfinite(z).all() or z.size(1)!=data.lengths[idx[0]]:
                raise ValueError('Invalid descriptor')
            storage[idx,view,:z.size(1)] = z
            count += len(idx)
            if j%32==0 or count==n:
                elapsed = time.perf_counter()-start
                print(name,view,count,n,round(elapsed,1),'s ETA',round(elapsed*(len(sets)*n/(view*n+count)-1)),flush=True)
    return dict(tokens=storage,lengths=data.lengths,
                target=torch.tensor([float(c['ef']) for c in data.cases],device='cuda'),
                info=dict(n=n,real_clips=sum(data.lengths),reads=sum(t-3 for t in data.lengths),
                          views=len(sets),seconds=time.perf_counter()-start,bytes=storage.numel()*4))


@torch.no_grad()
def predictions(head,cache,retain,device='cuda'):
    """Replay arrivals, including never placing short-case cache slack into the FIFO."""
    result = np.full((len(cache['lengths']),max(cache['lengths'])-3),np.nan)
    for ids in batches(cache['lengths'],32):
        n = cache['lengths'][ids[0]]
        x = cache['tokens'][ids,0,:n].to(device)
        stream = je.Online(head,retain)
        y = [stream.push(clip) for clip in x.unbind(1)][3:]
        result[ids,:n-3] = torch.stack(y,1).cpu().numpy()
    if not np.array_equal(np.isfinite(result).sum(1),np.array(cache['lengths'])-3):
        raise ValueError('Missing real reads')
    return result


def epoch_order(n,epoch):
    phase = torch.randint(2,(n,),generator=torch.Generator().manual_seed(42))
    order = torch.randperm(n,generator=torch.Generator().manual_seed(42+epoch))
    return order,(phase+epoch-1)%2


def metrics(y,target):
    keep = np.isfinite(y[:,4])
    e = y[keep,:5]-target[keep,None]
    return dict(M=float(abs(e[:,1:]).mean()),first=float(abs(e[:,0]).mean()),
                mean5=float(abs(e.mean(1)).mean()),bias=float(e[:,1:].mean()))


def fit(net,tr,val,arm,dest,ckpt,protocol):
    head = copy.deepcopy(net.ef).requires_grad_(True)
    # There are no explicit history-type tokens in C0; do not decay this dormant parameter.
    head.history_type.requires_grad_(False)
    params = [p for p in head.parameters() if p.requires_grad]
    groups = params
    if arm=='JN':
        groups = [dict(params=[p for p in params if p is not head.rho_logit]),
                  dict(params=[head.rho_logit],lr=protocol['rho_lr'],weight_decay=0.)]
    opt = torch.optim.AdamW(groups,lr=1e-5,weight_decay=.01)
    history,best,bad = [],None,0
    last = ckpt/(arm+'_last.pt')
    if last.exists():
        saved = torch.load(last,map_location='cpu',weights_only=False)
        if saved['protocol']!=protocol or saved['arm']!=arm:
            raise ValueError('Resume protocol changed')
        head.load_state_dict(saved['head'])
        opt.load_state_dict(saved['opt'])
        history,best,bad = saved['history'],saved['best'],saved['bad']
    retain = retention(arm)
    n = len(tr['lengths'])
    y = val['target'].cpu().numpy()
    for epoch in range(len(history)+1,(1 if protocol['smoke'] else 16)+1):
        if bad>=5:
            break
        start = time.perf_counter()
        order,views = epoch_order(n,epoch)
        total = 0.
        rho_grad = 0.
        head.train()
        for step,ids in enumerate(order.split(32),1):
            lengths = [tr['lengths'][i] for i in ids.tolist()]
            x = tr['tokens'][ids,views[ids],:max(lengths)].cuda()
            opt.zero_grad(set_to_none=True)
            loss = je.patient_loss(head,x,lengths,tr['target'][ids],retain)
            loss.backward()
            if arm=='JN' and head.rho_logit.grad is not None:
                rho_grad += float(head.rho_logit.grad.abs())
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            if step==1 and (not norm>0 or any(p.grad is None for p in params)):
                raise ValueError('Disconnected C0 readout')
            total += float(loss)*len(ids)
            if step==1 or step%80==0:
                print(arm,epoch,step,float(loss),float(norm),flush=True)
        elapsed = time.perf_counter()-start
        row = metrics(predictions(head.eval(),val,retain),y)
        if arm=='JN':
            if not rho_grad>0:
                raise ValueError('No gradient for history discount')
            row.update(rho=float(head.rho_logit.detach().sigmoid()),abs_grad_sum=rho_grad)
        history.append(dict(epoch=epoch,loss=total/n,train_seconds=elapsed,
                            seconds=time.perf_counter()-start,updates=step,augmented=int(views.sum()),**row))
        print(arm,history[-1],flush=True)
        if best is None or row['M']<best['M']:
            best = dict(epoch=epoch,M=row['M'],head=copy.deepcopy(head.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(head=head.state_dict(),opt=opt.state_dict(),arm=arm,protocol=protocol,
                               history=history,best=best,bad=bad),last)
        csv_rows(dest/(arm+'.csv'),history)
    csv_rows(dest/(arm+'.csv'),history)
    head.load_state_dict(best['head'])
    export = ckpt/(arm+'.pt')
    if not export.exists():
        atomic_torch_save(dict(source=protocol['sha256'],arm=arm,epoch=best['epoch'],head=head.state_dict()),export)
    saved = torch.load(export,map_location='cpu',weights_only=False)
    if (saved['arm']!=arm or saved['source']!=protocol['sha256'] or saved['epoch']!=best['epoch']
            or any(not torch.equal(v.cpu(),saved['head'][k]) for k,v in head.state_dict().items())):
        raise ValueError('Export mismatch')
    return head.eval().requires_grad_(False),dict(epoch=best['epoch'],M=best['M'],epochs=len(history),
            sha256=file_hash(export),seconds=sum(r['seconds'] for r in history))


@torch.no_grad()
def dense(net,head,retain,x,save=False):
    stream = je.Online(head,retain)
    state = None
    times,live,masks,ef = [],[],[],[]
    torch.cuda.synchronize()
    for clip in x.split(16,1):
        t = time.perf_counter()
        out = net.backbone.stream_clip(clip,state)
        state = out['final_state']
        mask = net.seg(out['features'].flatten(0,1),14).argmax(1).repeat_interleave(2,0)
        pred = stream.push(out['frame_outputs'].mean(2))
        if save:
            masks.append(mask)
            if pred is not None:
                ef.append(pred)
        del out,mask,pred
        torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1000)
        extra = list(stream.history[:2]) if stream.history else []
        live.append(parent._storage_bytes([state,*stream.fifo,*extra]))
    if len(set(live[3:]))!=1:
        raise ValueError('Unbounded storage')
    if save:
        return torch.cat(masks),torch.cat(ef)
    return live,times


def summarize_times(times,live):
    t = np.asarray(times)
    if t.shape!=(20,len(live)) or len(live) not in (8,16) or not np.isfinite(t).all() or (t<=0).any():
        raise ValueError('Incomplete dense timing trace')
    pct = lambda v:np.percentile(v,[50,95]).tolist()
    return dict(all_ms=pct(t.sum(1)),through_first_ef_ms=pct(t[:,:4].sum(1)),update_ms=pct(t[:,4:]),
                live_bytes=live,step_ms_p50_p95=np.percentile(t,[50,95],axis=0).T.tolist(),
                ends=list(range(16,16*len(live)+1,16)))


@torch.no_grad()
def measure(net,heads,x):
    result = {}
    masks,reference = dense(net,heads['parent'],False,x,True)
    if x.size(1)==128:
        y,z = parent.timed_stream([net],x,True)
        torch.testing.assert_close(reference,y,rtol=0,atol=.0001)
        if not torch.equal(masks,z):
            raise ValueError('Original dense replay mismatch')
    for arm,head in heads.items():
        retain = retention(arm)
        actual,y = dense(net,head,retain,x,True)
        if not torch.equal(actual,masks):
            raise ValueError('Dense segmentation mismatch')
        if arm=='parent':
            torch.testing.assert_close(y,reference,rtol=0,atol=.0001)
        z = encode(net,x)
        reads,_ = je.packed(head,z,[x.size(1)//16],retain)
        torch.testing.assert_close(y,torch.cat(reads),rtol=0,atol=.0001)
        del z,reads,y,actual
        for _ in range(3):
            dense(net,head,retain,x)
        times = []
        for _ in range(20):
            live,ts = dense(net,head,retain,x)
            times.append(ts)
        result[arm] = dict(summarize_times(times,live),dense_equal_frames=len(masks))
    if result['JE']['live_bytes'][-1]-result['parent']['live_bytes'][-1]!=260:
        raise ValueError('Unexpected storage retained')
    if 'JA' in result and result['JA']['live_bytes']!=result['JE']['live_bytes']:
        raise ValueError('JA should not grow the cache')
    return result


@torch.no_grad()
def benchmark(net,heads,templates,x,tr):
    result = parent.benchmark(net,templates,x)
    result.update(measure(net,heads,x))
    first = next((c for c in tr if c['frames']>=256),None)
    result['train256'] = (dict(case=opaque(first['patient']),selection='first eligible TRAIN, illustration only',
                               **measure(net,heads,frames(first,0,256)[None].cuda()))
                          if first else dict(unavailable='No 256-frame TRAIN case in this run'))
    return result


def per_case(y,target):
    e = y-target[:,None]
    a = abs(e)
    d = dict(M=a[:,1:5].mean(1),mean5=abs(e[:,:5].mean(1)),bias_M=e[:,1:5].mean(1),
             bias_mean5=e[:,:5].mean(1))
    if y.shape[1]>=9:
        d['late'] = a[:,5:9].mean(1)
    for i in range(y.shape[1]):
        d[f'mae{64+i*16}'] = a[:,i]
        d[f'bias{64+i*16}'] = e[:,i]
    return d


def groups(outputs,target,limit,contrasts=None):
    width = limit//16-3
    keep = np.isfinite(outputs['parent'][:,width-1])
    if not keep.any():
        return {}
    groups = {}
    for name,use in [('all',keep),('under40',keep&(target<40)),('40to50',keep&(target>=40)&(target<50)),
                     ('under50',keep&(target<50)),('50plus',keep&(target>=50))]:
        n = int(use.sum())
        if not n:
            continue
        d = {k:per_case(y[use,:width],target[use]) for k,y in outputs.items()}
        keys = list(d['parent'])
        item = {metric:{k:float(v[metric].mean()) for k,v in d.items()} for metric in keys}
        if contrasts is None:
            contrasts = [('cumulative','parent'),('JT','parent'),('JE','parent'),('JE','JT'),('JE','cumulative')]
            if 'JA' in outputs:
                contrasts.extend(('JA',k) for k in SYSTEMS)
        def matrix(i):
            return np.column_stack([d[pair[i]][metric] for pair in contrasts for metric in keys])
        ci = paired(matrix(0),matrix(1)).reshape(len(contrasts),len(keys),5)
        item['paired_delta_lo_hi'] = {a+'-'+b:{key:v[2:].tolist() for key,v in zip(keys,rows)}
                                      for (a,b),rows in zip(contrasts,ci)}
        groups[name] = dict(n=n,**item)
    return groups


@torch.no_grad()
def endpoint(net,heads,cases,runtime,folder,dest,split,protocol,locks):
    data = Prefix(cases,256)
    target = np.array([float(c['ef']) for c in cases])
    outputs = {k:np.full((len(data),13),np.nan) for k in heads}
    shares = ({k:np.full((len(data),13),np.nan) for k in ('JE','JA')}
              if split=='val' and 'JA' in heads else {})
    order = list(batches(data.lengths,runtime['batch']))
    loader = torch.utils.data.DataLoader(data,batch_sampler=order,num_workers=2,prefetch_factor=1)
    start,count = time.perf_counter(),0
    for j,(idx,x) in enumerate(zip(order,loader,strict=True)):
        streams = {k:je.Online(h,retention(k)) for k,h in heads.items()}
        state = None
        for i,clip in enumerate(x.cuda().split(16,1)):
            out = net.backbone.stream_clip(clip,state)
            state = out['final_state']
            desc = out['frame_outputs'].mean(2)
            for k,stream in streams.items():
                trace = [] if k in shares else None
                value = stream.push(desc,shares=trace)
                if i>=3:
                    outputs[k][idx,i-3] = value.cpu().numpy()
                    if trace is not None:
                        shares[k][idx,i-3] = trace[0].cpu().numpy()
        count += len(idx)
        if j%16==0 or count==len(data):
            print(split,count,len(data),round(time.perf_counter()-start,1),'s',flush=True)
    seconds = time.perf_counter()-start
    outputs['cumulative'] = outputs['parent'].cumsum(1)/np.arange(1,14)
    valid = np.arange(13)[None,:]<(np.asarray(data.lengths)-3)[:,None]
    if any(not np.array_equal(np.isfinite(y),valid) for y in outputs.values()):
        raise ValueError('Missing or fabricated reads')
    cohorts = {str(n):groups(outputs,target,n) for n in (128,192,256)}
    primary = cohorts['128']['all']
    if primary['n']!={'val':1131,'test':1104}[split]:
        raise ValueError('Wrong matched group')
    ref = read(folder/(split+'.json'))['metrics']
    if abs(primary['M']['parent']-ref['instant'])>.001:
        raise ValueError('Wrong parent replay')
    if split=='val':
        for a in shares.values():
            if not np.array_equal(np.isfinite(a),valid) or np.any(a[:,0]!=0) or not ((a[valid]>=0)&(a[valid]<=1)).all():
                raise ValueError('Invalid attention fractions')
        for arm in locks:
            if abs(primary['M'][arm]-locks[arm]['M'])>.001:
                raise ValueError('Locked C0 replay mismatch')
        csv_rows(dest/'val_reads.csv',[dict(case=opaque(cases[i]['patient']),target=target[i],
            nframes=cases[i]['frames'],end=64+16*j,**{k:y[i,j] for k,y in outputs.items()},
            **{k+'_history_share':v[i,j] for k,v in shares.items()})
            for i,j in zip(*valid.nonzero())])
    reads = {}
    for j in range(13):
        use = valid[:,j]
        if use.any():
            e = {k:y[use,j]-target[use] for k,y in outputs.items()}
            reads[str(64+16*j)] = dict(n=int(use.sum()),**{k:dict(mae=float(abs(v).mean()),bias=float(v.mean()))
                                                           for k,v in e.items()})
    tail = {k:y[np.arange(len(target)),valid.sum(1)-1]-target for k,y in outputs.items()}
    stats = dict(source=protocol['source'],n=len(target),prefix_cohorts=cohorts,available=reads,
                 last_available={k:dict(mae=float(abs(v).mean()),bias=float(v.mean())) for k,v in tail.items()},
                 frozen_seg_metrics=ref,seconds=seconds,bootstrap='5000 paired patients, percentile 95%, seed 20261215')
    write_json(dest/(split+'.json'),stats)
    print(split,primary['M'],flush=True)
    return cohorts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','smoke','run'))
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,protocol,folder,path = plan(args.tag,smoke)
    print(protocol,flush=True)
    if args.action=='plan':
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        manifest_path = cfg['data']['ef_recipe']['data']['manifest']
        manifest = _load_manifest(manifest_path)
        tr,va = [manifest[k][:(32 if smoke else None)] for k in ('train','val')]
        dev = {c['patient'] for c in tr+va}
        if ('test' in manifest or len(dev)!=len(tr)+len(va) or
                (not smoke and (len(tr),len(va))!=(7427,1279))):
            raise ValueError('Incorrect development population')
        aug,per_frame,preset = build_echo_augment_config(cfg['data']['seg_recipe']['data']['augmentation'],112)
        if per_frame:
            raise ValueError('Incoherent augmentation')
        net = parent.experiment(cfg).model.cuda()
        jod.jo.load_net(net,path)
        net.requires_grad_(False)
        protocol.update(frozen=signature(net),manifest=file_hash(manifest_path),augmentation=preset)
        lock_selection(dest/'protocol.json',protocol)
        views = [Prefix(tr,192),Prefix(tr,192,aug)]
        runtime = tune(net,views[0])
        write_json(dest/'runtime.json',runtime)
        print('Throughput',runtime,flush=True)
        val = extract(net,[Prefix(va,128)],runtime,'val')
        base = predictions(net.ef,val,False)
        first = predictions(net.ef,val,True)[:,0]
        np.testing.assert_allclose(first,base[:,0],atol=.0001,rtol=0)
        from tools.run_ar_jg import replay
        audit = replay(va,dict(base=torch.from_numpy(base),valid=torch.from_numpy(np.isfinite(base)),
                               target=val['target']),folder,protocol['source'],smoke)
        train = extract(net,views,runtime,'train')
        write_json(dest/'baseline.json',dict(replay=audit,train=train['info'],val=val['info']))
        heads,locks = dict(parent=net.ef),{}
        for arm in ARMS:
            heads[arm],locks[arm] = fit(net,train,val,arm,dest,ckpt,protocol)
        del train,val
        if signature(net)!=protocol['frozen'] or any(p.grad is not None for p in net.parameters()):
            raise ValueError('Frozen model changed')
        names = ['protocol.json','runtime.json','baseline.json','JT.csv','JE.csv','timing.json']
        if not smoke:
            lock_selection(dest/'TEST_LOCK.json',dict(parent=protocol['sha256'],**locks))
        if not (dest/'timing.json').exists():
            x = frames(next(c for c in va if c['frames']>=128),0,128)[None].cuda()
            write_json(dest/'timing.json',benchmark(net,heads,templates,x,tr))
        if smoke:
            mark_done(dest,names)
            return
        timing = read(dest/'timing.json')
        stats = endpoint(net,heads,va,runtime,folder,dest,'val',protocol,locks)
        promote = {k:je.useful(stats['128'],k,timing[k]['all_ms'][0]<timing['two']['all_ms'][0]) for k in ARMS}
        lock_selection(dest/'decision.json',dict(split='val',candidate=promote,
                         strong_contrast=je.strong(stats['128'],stats['192'])))
        test = build_manifest(Path(manifest['root']),seed=cfg['data']['seed'],recent_frames=64,
                              local_frames=16,max_prefix=0,splits=('test',),minimum_frames=64)['test']
        if len(test)!=1267 or dev.intersection(c['patient'] for c in test) or len({c['patient'] for c in test})!=len(test):
            raise ValueError('Invalid held-out population')
        endpoint(net,heads,test,runtime,folder,dest,'test',protocol,locks)
        mark_done(dest,names+['TEST_LOCK.json','decision.json','val.json','val_reads.csv','test.json'])


if __name__=='__main__':
    main()
