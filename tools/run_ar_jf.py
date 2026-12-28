"""JF: one frame-conditioned refinement on a sealed shared segmentation model."""
import argparse
import copy
import gc
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jf as jf, ar_jd as jd
from research_pipeline.ar_natural_seg import NaturalVideos
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_je as je, run_ar_jx as jx, run_ar_jd as prior
from tools.run_ar_joint_stream import benchmark,experiment,js,heldout,timed_stream,ef_report
from tools.run_ar_natural_seg import paired,pair_stats
from tools.run_patch8_stage_a import read,lock_selection
from utils.checkpoint import atomic_torch_save
from utils.final_temporal_data import _load_manifest

ROOT = je.parent.FS/'outputs_ar_jf'
JX = jx.ROOT/'result/ar_jx_20261217'


def plan(tag,smoke):
    cfg,templates,p,folder,path = je.plan(tag,smoke)
    if not verify_done(JX) or not verify_done(jx.jp.JE):
        raise ValueError('Unsealed earlier arms')
    for prev in (JX,jx.jp.JE):
        if read(prev/'protocol.json')['sha256']!=p['sha256']:
            raise ValueError('Base changed')
    protocol = dict(source=p['source'],sha256=p['sha256'],smoke=smoke,
        code=[file_hash(k) for k in (__file__,jf.__file__,js.__file__,jd.__file__)],
        rule='JD three-view rotation, FP32 batch64 seed42 AdamW .001 wd .01 norm1; 24 epochs patience6',
        update='817 parameters only; edge-weighted BCE per real frame. No probability equality claim.',
        small='ES area <= 25th percentile of smaller distinct original TRAIN masks; descriptive only',
        selection='earliest highest patient VAL Dice; +.03 pp, global/ED/ES >= -.02 pp, exact EF, <=15% overhead and faster than two')
    return cfg,templates,protocol,folder,path


@torch.no_grad()
def extract(net,sets,name,*,with_pair=False):
    n,v = len(sets[0]),len(sets)
    shape = (n,v,2,112,112)
    images = torch.empty((*shape[:3],2,112,112) if with_pair else shape,device='cuda')
    margins = torch.empty(shape,device='cuda')
    masks = torch.empty(shape,dtype=torch.uint8,device='cuda')
    reader = jd.TokenReader(net.backbone)
    start = time.perf_counter()
    coverage = []
    for j,ds in enumerate(sets):
        if ds.records!=sets[0].records:
            raise ValueError('Different case order')
        loader = torch.utils.data.DataLoader(ds,batch_size=12,num_workers=2,prefetch_factor=1,collate_fn=prior.identity)
        offset = clips = pad = shifted = 0
        for batch in loader:
            b = len(batch)
            stop = offset+b
            tokens = reader(batch).flatten(0,1)
            logits = net.seg(tokens,14)
            image = jf.targets(batch,'cuda')
            m = logits[:,1]-logits[:,0]
            if not torch.equal(m>0,logits.argmax(1).bool()) or not torch.isfinite(m).all():
                raise ValueError('Nonfinite or wrong coarse masks')
            if with_pair:
                from research_pipeline.ar_jh import paired_input
                images[offset:stop,j] = paired_input(batch,image).view(b,2,2,112,112)
            else:
                images[offset:stop,j] = image.view(b,2,112,112)
            margins[offset:stop,j] = m.view(b,2,112,112)
            masks[offset:stop,j].copy_(torch.stack([r['mask'] for r in batch]))
            shifted += sum(r.get('source_start',0)>0 for r in batch)
            clips += sum(len(r['video'])//16 for r in batch)
            pad += sum(r['pad'] for r in batch)
            offset = stop
            if stop%480==0 or stop==n:
                t = time.perf_counter()-start
                print(name,j,stop,n,round(t,1),'s ETA',round(t*(n*v/(n*j+stop)-1)),flush=True)
        if offset!=n:
            raise ValueError('Incomplete view')
        coverage.append(dict(patients=n,targets=n*2,clips=clips,pad=pad,shifted=shifted))
    gray = images[:,:,:,0] if with_pair else images
    if not (gray.amin()>=0 and gray.amax()<=1 and masks.amax()<=1):
        raise ValueError('Image or mask range')
    return (images,margins,masks),dict(seconds=time.perf_counter()-start,views=coverage,
                                     bytes=images.numel()*4+margins.numel()*5)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=getattr(model,'lr',.001),weight_decay=.01)


def tune(model,train):
    trials = []
    ids = jd.schedule(len(train[0]),3,1)[:64]
    for micro in (16,32,64):
        replica = copy.deepcopy(model)
        opt = optimizer(replica)
        torch.cuda.reset_peak_memory_stats()
        jf.update(replica,opt,train,ids,micro)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(6):
            jf.update(replica,opt,train,ids,micro)
        torch.cuda.synchronize()
        trials.append(dict(micro=micro,cases_s=6*len(ids)/(time.perf_counter()-t),peak=torch.cuda.max_memory_allocated()))
        if any(p.grad is None or not p.grad.norm()>0 for p in replica.parameters()):
            raise ValueError('Disconnected correction path')
    return dict(micro=max(trials,key=lambda r:r['cases_s'])['micro'],trials=trials)


def fit(model,train,val,protocol,dest,ckpt):
    opt = optimizer(model)
    last = ckpt/'last.pt'
    hist,best,bad = [],None,0
    if last.exists():
        s = torch.load(last,map_location='cpu',weights_only=False)
        if s['protocol']!=protocol:
            raise ValueError('Changed inputs')
        model.load_state_dict(s['model'])
        opt.load_state_dict(s['opt'])
        hist,best,bad,runtime = s['history'],s['best'],s['bad'],s['runtime']
    else:
        runtime = tune(model,train)
    write_json(dest/'runtime.json',runtime)
    print('Throughput',runtime,flush=True)
    n = len(train[0])
    for epoch in range(len(hist)+1,(1 if protocol['smoke'] else 24)+1):
        if bad>=6:
            break
        start = time.perf_counter()
        total = torch.zeros((),device='cuda')
        model.train()
        for step,ids in enumerate(jd.schedule(n,3,epoch).split(64),1):
            loss,norm = jf.update(model,opt,train,ids,runtime['micro'])
            total += loss*len(ids)
            if step==1:
                print(epoch,'update',step,float(loss),float(norm),flush=True)
                if not norm>0:
                    raise ValueError('Zero first gradient')
        stats = jf.validate(model.eval(),val)
        hist.append(dict(epoch=epoch,train_loss=float(total)/n,seconds=time.perf_counter()-start,updates=step,**stats))
        print(hist[-1],flush=True)
        if not best or stats['dice']>best['dice']:
            best = dict(epoch=epoch,dice=stats['dice'],model=copy.deepcopy(model.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=protocol,history=hist,best=best,bad=bad,runtime=runtime,
                               model=model.state_dict(),opt=opt.state_dict()),last)
        csv_rows(dest/'metrics.csv',hist)
    csv_rows(dest/'metrics.csv',hist)
    model.load_state_dict(best['model'])
    model.eval().requires_grad_(False)
    path = ckpt/'best.pt'
    if not path.exists():
        atomic_torch_save(dict(source=protocol['sha256'],epoch=best['epoch'],model=model.state_dict()),path)
    data = torch.load(path,map_location='cpu',weights_only=False)
    if (data['epoch']!=best['epoch'] or data['source']!=protocol['sha256'] or
            any(not torch.equal(data['model'][k],v.cpu()) for k,v in model.state_dict().items())):
        raise ValueError('Export mismatch')
    return dict(epoch=best['epoch'],dice=best['dice'],epochs=len(hist),sha256=file_hash(path))


@torch.no_grad()
def timing(net,templates,model,x):
    stats = benchmark(net,templates,x)
    y0,_ = timed_stream([net],x,True)
    y,mask = timed_stream([net],x,True,frame_refiner=model)
    sample = dict(video=x[0],targets=tuple(range(128)),nframes=128,ef=0.)
    ys,z = js.forward(net,[sample],dense=True,frame_refiner=model)
    if not torch.equal(y0,y) or not torch.equal(mask.bool(),z[:,2]>0):
        raise ValueError('Dense readout drift')
    torch.testing.assert_close(y,ys[0],atol=.0001,rtol=0)
    for _ in range(3):
        timed_stream([net],x,frame_refiner=model)
    torch.cuda.reset_peak_memory_stats()
    events = [timed_stream([net],x,frame_refiner=model) for _ in range(20)]
    t = np.asarray([v[0] for v in events])
    stats['JF'] = dict(je.summarize_times(t,events[0][1]),first_clip_ms=np.percentile(t[:,0],[50,95]).tolist(),
                       first_ef_step_ms=np.percentile(t[:,3],[50,95]).tolist(),peak_allocated=torch.cuda.max_memory_allocated())
    stats['overhead'] = stats['JF']['all_ms'][0]/stats['shared']['all_ms'][0]-1
    return stats


@torch.no_grad()
def report(net,model,data,split,dest,folder,anchor,best,perf,threshold):
    updated,original = [],[]
    start = time.perf_counter()
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        pred,z = js.forward(net,batch,dense=True,frame_refiner=model)
        new = None if z is None else torch.stack((torch.zeros_like(z[:,2]),z[:,2]),1)
        original.extend(js.rows_for(batch,pred,None if z is None else z[:,:2]))
        updated.extend(js.rows_for(batch,pred,new))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(batch),len(data),round(time.perf_counter()-start,1),'s',flush=True)
    audit = je.jod.identical(updated,original)
    seg = lambda rows:[r for r in rows if r['view']=='seg']
    rows,stats = paired(seg(original),seg(updated))
    small = [r for r in rows if r['phase']=='ES' and r['t']<=threshold]
    if small:
        stats['small_ES'] = pair_stats(small)
    ref = read(folder/(split+'.json'))['metrics']
    metrics = js.reduce(updated,anchor)[0]
    if (abs(stats['all']['S0']-ref['dice_mean'])>1e-6 or abs(metrics['instant']-ref['instant'])>1e-6 or
            metrics['patients']!=ref['patients'] or metrics['source_frames']!=ref['source_frames']):
        raise ValueError('Parent replay or coverage mismatch')
    renamed = lambda r:{k.replace('S0','base').replace('S1','JF'):v for k,v in r.items()}
    ef_rows,_ = ef_report(updated,split)
    if split=='val':
        if abs(metrics['dice_mean']-best['dice'])>1e-5:
            raise ValueError('Dense selection replay drift')
        csv_rows(dest/'val_seg.csv',[renamed(r) for r in rows])
        csv_rows(dest/'val_ef.csv',[je.jod.jo.remap(r,'JS1','JF') for r in ef_rows])
        gate = jf.gate(stats['all']['delta_pp'],stats['all']['global_delta_pp'],
                       stats['ED']['delta_pp'],stats['ES']['delta_pp'],
                       *(perf[k]['all_ms'][0] for k in ('JF','shared','two')))
        lock_selection(dest/'decision.json',dict(split='val',candidate=gate,J=metrics['joint_score'],
                      overhead=perf['overhead'],small_threshold=threshold))
    else:
        metrics.pop('joint_score')
    write_json(dest/(split+'.json'),dict(metrics=metrics,seg={k:renamed(v) for k,v in stats.items()},
            ef_shared_output=audit,coverage=data.stats(),small_threshold=threshold))
    print(split,metrics,stats['all'],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('plan','smoke','run'))
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,protocol,folder,path = plan(args.tag,smoke)
    print('JF',protocol,flush=True)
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
        exp = experiment(cfg)
        net = exp.model
        je.jod.jo.load_net(net,path)
        net.requires_grad_(False)
        m = jf.Refiner().cuda()
        if sum(p.numel() for p in m.parameters())!=817:
            raise ValueError('Wrong model')
        data = cfg['data']['seg_recipe']['data']
        manifest = _load_manifest(data['coverage_manifest'])
        limit = 64 if smoke else None
        tr = [jd.TrainViews(manifest,data['augmentation'],v,limit) for v in range(3)]
        val = NaturalVideos(manifest,'val',42,limit=limit)
        protocol.update(frozen=je.signature(net),manifest=file_hash(data['coverage_manifest']))
        if ('test' in manifest or protocol['manifest']!=read(folder/'protocol.json')['manifest']
                or (not smoke and (len(tr[0]),len(val))!=(7460,1288))):
            raise ValueError('Wrong cohort')
        lock_selection(dest/'protocol.json',protocol)
        x = val[next(i for i,c in enumerate(val.cases) if c['frames']>=128)]['video'][None,:128].cuda()
        with torch.no_grad():
            a,b = timed_stream([net],x,True)
            u,v = timed_stream([net],x,True,frame_refiner=m)
            if not torch.equal(a,u) or not torch.equal(b,v):
                raise ValueError('Zero initialization mismatch')
            del a,b,u,v
        if (dest/'TEST_LOCK.json').exists():
            best = read(dest/'TEST_LOCK.json')['JF']
            if file_hash(ckpt/'best.pt')!=best['sha256']:
                raise ValueError('Changed selected model')
            m.load_state_dict(torch.load(ckpt/'best.pt',map_location='cpu',weights_only=False)['model'])
            m.eval().requires_grad_(False)
            threshold = read(dest/'cache.json')['small_threshold']
        else:
            dev,vi = extract(net,[val],'VAL')
            initial = jf.validate(m,dev,check=True)
            if not smoke and abs(initial['dice']-read(folder/'val.json')['metrics']['dice_mean'])>1e-5:
                raise ValueError('Cached parent replay drift')
            train,ti = extract(net,tr,'TRAIN')
            if not smoke and ti['views']!=read(folder/'cache.json')['train']['views']:
                raise ValueError('Changed training population')
            area = train[2][:,0].sum((-1,-2))
            subset = area[area[:,0]!=area[:,1]].amin(1).cpu().numpy()
            threshold = float(np.percentile(subset,25))
            write_json(dest/'cache.json',dict(initial=initial,train=ti,val=vi,small_threshold=threshold,
                       train_threshold_n=len(subset)))
            best = fit(m,train,dev,protocol,dest,ckpt)
            del train,dev
            gc.collect()
        if je.signature(net)!=protocol['frozen'] or any(p.grad is not None for p in net.parameters()):
            raise ValueError('Frozen model changed')
        if not (dest/'timing.json').exists():
            write_json(dest/'timing.json',timing(net,templates,m,x))
        names = ['protocol.json','cache.json','timing.json','runtime.json','metrics.csv']
        if not smoke:
            lock_selection(dest/'TEST_LOCK.json',dict(parent=protocol['sha256'],JF=best,selection='VAL patient Dice'))
            for split in ('val','test'):
                if not (dest/(split+'.json')).exists():
                    dataset = exp.val if split=='val' else heldout(cfg,exp)
                    report(net,m,dataset,split,dest,folder,cfg['stages'][0]['anchor'],best,
                           read(dest/'timing.json'),threshold)
            names += ['TEST_LOCK.json','decision.json','val.json','test.json','val_seg.csv','val_ef.csv']
        mark_done(dest,names)


if __name__=='__main__':
    main()
