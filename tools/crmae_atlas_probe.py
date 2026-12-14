"""No-training local/AutoDL probes for the CRMAE VAL figure atlas."""

import argparse
from collections import deque
import json
from pathlib import Path
import platform
import sys
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from models.downstream import ViTPatchSegDecoder
from models.ef_readout import TemporalEFReadout
from models.final_temporal_mae import load_final_model
from research_pipeline.artifacts import file_hash, write_json
from research_pipeline.echo import TemporalTask
from tools.crmae_figure_atlas import DEFAULT, PAIR, ROOT, development, opaque, periodicity, read_csv, read_video
from tools.run_ar_ef_geometry import decode_window
from utils.final_temporal_execution import encode_window
from utils.final_temporal_streaming import _ClipStream


LOCKS={ 'ef':(21,'e7c72e5f458fc50520feb4c874d7ceaed152feaf6b2e632c9a2f9ff7b8aa11ff'),
        'seg':(48,'a7bfdc71462e6013785fbd06d7dc276403916bab7035b1f58dd195a0fefb904f')}


def model(path,task,device):
    epoch,sha = LOCKS[task]
    if file_hash(path)!=sha: raise ValueError(f'{task}: not the expected archived A-R FT weight')
    data=torch.load(path,map_location='cpu',weights_only=False)
    net,_,_=load_final_model(path)
    if (net.local_frames,net.embed_dim,net.patch_size,net.memory_slots,net.forward_variant,data['epoch'])!=(16,384,8,1,'mid_read',epoch):
        raise ValueError('Unexpected architecture or epoch')
    wrap=TemporalTask(net,task,'finetune',64,'final',False)
    if task=='seg':
        wrap.head=ViTPatchSegDecoder(net.embed_dim,2,net.token_grid[1],net.patch_size,192,4,3)
        pos = wrap.head.pos_embed.detach().clone()
        del wrap.head.pos_embed
        wrap.head.pos_embed = torch.nn.Parameter(pos)
        for layer in wrap.head.modules():
            if isinstance(layer,torch.nn.LayerNorm): layer.eps=net.decoder_norm.eps
    elif not isinstance(wrap.head,TemporalEFReadout): raise ValueError('Expected C0')
    wrap.load_state_dict(data['model'],strict=True)
    return wrap.to(device).eval().requires_grad_(False)


def tensor(x,device):
    return torch.from_numpy(x.copy()).to(device=device,dtype=torch.float32)[None,:,None].expand(-1,-1,3,-1,-1)/255


def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def quality(x):
    # Non-learned image quality proxies, not a clinical visibility score.
    y=x[:,20:100,28:88].astype(np.float32)/255
    edge=(np.abs(np.diff(y,axis=1)).mean()+np.abs(np.diff(y,axis=2)).mean())/2
    return dict(central_gradient=float(edge),central_brightness=float(y.mean()))


def history(args,ef,rows,counts,dev):
    e0=ROOT/'outputs'/PAIR
    ref=read_csv(e0/'single_windows.csv'); lookup={r['patient']:r for r in ref}
    if len(lookup)!=len(ref): raise ValueError('E0 single cohort duplicated patients')
    tiers=(0,16,32,64,128)
    pools={h:sorted([p for p in lookup if rows[p]['Split']=='VAL' and int(lookup[p]['recent_start'])>=h
                    and int(lookup[p]['recent_start'])+64<=counts[p]],key=opaque) for h in tiers}
    common=pools[128][:args.history_cases]
    chosen={p:set(tiers) for p in common}
    for h in tiers:
        for p in [p for p in pools[h] if p not in pools[128]][:args.extra_per_h]:
            chosen.setdefault(p,{0}).add(h)
    measurements=[]
    for p,hs in chosen.items():
        v=read_video(args.data/'Videos'/f'{p}.avi')
        if len(v)!=counts[p]: raise ValueError('History video length mismatch')
        ref=lookup[p]; start=int(ref['recent_start']); fps=float(ref['fps']); target=float(ref['target'])
        recent=v[start:start+64]; q=quality(recent)
        for h in sorted(hs):
            for kind in (('real','repeat') if h>=32 else ('real',)):
                x=v[start-h:start+64]
                if kind=='repeat': x=np.concatenate((np.tile(x[:16],(h//16,1,1)),recent))
                if len(x)!=h+64 or not np.array_equal(x[-64:],recent): raise AssertionError('Recent window changed')
                x=tensor(x,dev)
                # A natural stream retains only the recipient's last 4 descriptor clips.
                stream=_ClipStream(ef.backbone)
                for i in range(0,h+64,16):
                    stream.update(x[:,i:i+16],p,np.arange(start-h+i,start-h+i+16)[None])
                out=stream.read()
                if out['source_indices'].cpu().flatten().tolist()!=list(range(start,start+64)): raise AssertionError('FIFO changed target window')
                prediction=float(ef.head(out['descriptors'],0))*100
                if not h:
                    orig=encode_window(ef.backbone,x)['sequences']['final']
                    torch.testing.assert_close(orig,out['descriptors'],atol=1e-6,rtol=1e-5)
                measurements.append(dict(case=opaque(p),common=p in common,h=h,kind=kind,start=start,fps=fps,
                    prior_s=h/fps,target=target,prediction=prediction,abs_error=abs(prediction-target),
                    h0_reference=float(ref['prediction']),fifo_bytes=stream.tensor_bytes(),**q))
        print('history',opaque(p),sorted(hs),flush=True)
        write_json(args.output/'probe_history.json',dict(rows=measurements,eligible={str(k):len(v) for k,v in pools.items()},
                   n_common=len({r['case'] for r in measurements if r['common']}),completed_cases=len({r['case'] for r in measurements}),
                   planned_cases=len(chosen),scope='E0 original single start, VAL only, independent A-R EF21 FP32',
                   checkpoint_sha256=LOCKS['ef'][1],device=str(dev)))


def probe_examples(args,seg,rows,counts,dev):
    selection=args.output/'data'/'P3_probe_cases.json'
    if selection.is_file():
        rev={opaque(p):p for p in counts if rows[p]['Split']=='VAL'}
        chosen=[rev[k] for k in json.loads(selection.read_text())][:args.cines]
    else:
        proposed=[]
        for p in sorted((p for p in counts if rows[p]['Split']=='VAL' and counts[p]>=192),key=opaque)[:64]:
            x=read_video(args.data/'Videos'/f'{p}.avi'); lag,_,_=periodicity(x,float(rows[p]['FPS']))
            if lag and len(x)==counts[p]: proposed.append((p,len(x)//lag))
        chosen=[p for p,n in sorted(proposed,key=lambda x:(-x[1],opaque(x[0])))[:args.cines]]
    output=[]
    for p in chosen:
        x=read_video(args.data/'Videos'/f'{p}.avi'); fps=float(rows[p]['FPS'])
        if len(x)!=counts[p]: raise ValueError('Cine actual length mismatch')
        n=min(len(x),args.cine_frames)//16*16
        (area,confidence),=decode_window(seg,tensor(x[:n],dev),decode_batch=16)
        output.append(dict(case=opaque(p),fps=fps,frames_total=len(x),measured=n,step=2,tubelet_center_offset=.5,
                           area=area,confidence=confidence))
        print('dense cine',opaque(p),n,flush=True)
        write_json(args.output/'probe_geometry.json',output)


def timing(args,ef,rows,counts,dev):
    import psutil
    p=min((p for p in counts if rows[p]['Split']=='VAL' and counts[p]>=args.timing_frames),key=opaque)
    decoded=read_video(args.data/'Videos'/f'{p}.avi')
    n=args.timing_frames//16*16
    source=tensor(decoded[:n],dev)
    proc=psutil.Process(); result=[]
    for rep in range(3):
        stream=_ClipStream(ef.backbone)
        # Warm CUDA/BLAS outside the measured fresh stream.
        ef.backbone.stream_clip(source[:,:16],None); sync(dev)
        base=proc.memory_info().rss; peak=[base]; done=threading.Event()
        def sample():
            while not done.wait(.005): peak[0]=max(peak[0],proc.memory_info().rss)
        watcher=threading.Thread(target=sample,daemon=True);watcher.start()
        if dev.type=='cuda': torch.cuda.reset_peak_memory_stats(dev)
        try:
            elapsed=0.
            for i in range(0,n,16):
                t=time.perf_counter()
                stream.update(source[:,i:i+16],p,np.arange(i,i+16)[None]); sync(dev)
                dt=time.perf_counter()-t; elapsed+=dt
                result.append(dict(rep=rep,received=i+16,update_ms=1000*dt,cumulative_ms=1000*elapsed,
                      persistent_bytes=stream.tensor_bytes(),sampled_peak_rss_delta_bytes=peak[0]-base,
                      cuda_peak_bytes=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None))
        finally:
            done.set();watcher.join()
    write_json(args.output/'probe_timing.json',dict(case=opaque(p),device=str(dev),threads=torch.get_num_threads(),torch=str(torch.__version__),
                   platform=platform.platform(),dtype='float32',scope='A-R EF21 _ClipStream update only; decode, file IO, collection and head excluded',rows=result))


def operators(args,ef,rows,counts,dev):
    from models.variable_clip import segment
    horizons=(16,32,64,96,128)
    p=min((p for p in counts if rows[p]['Split']=='VAL' and counts[p]>=max(horizons)),key=opaque)
    source=tensor(read_video(args.data/'Videos'/f'{p}.avi')[:max(horizons)],dev)
    net=ef.backbone
    net.variable_flat_position=True
    segment(net,source[:,:16],None);sync(dev)
    result=[]
    def run(fn):
        sync(dev);t=time.perf_counter();out=fn();sync(dev)
        return out,1000*(time.perf_counter()-t)
    for rep in range(2):
        oldf=oldc=None
        for i in range(16,max(horizons)+1,16):
            actual=source[:,i-16:i]
            def serial():
                state=oldf
                for frame in actual.split(1,1):
                    _,state,_=segment(net,frame,state)
                return state
            oldf,f=run(serial)
            (_,oldc,_),c=run(lambda:segment(net,actual,oldc))
            if i not in horizons: continue
            for name,t in [('Frame-recursive surrogate',f),('Clip-Recurrent operator',c)]:
                result.append(dict(rep=rep,frames=i,architecture=name,update_ms=t))
            for name,visible in [('Global prefix replay',source[:,:i]),('Sliding W64 replay',source[:,max(0,i-64):i])]:
                if name=='Global prefix replay' and i>args.global_operator_cap: continue
                _,t=run(lambda:segment(net,visible,None)); result.append(dict(rep=rep,frames=i,architecture=name,update_ms=t))
    write_json(args.output/'probe_operators.json',dict(case=opaque(p),dtype='float32',device=str(dev),threads=torch.get_num_threads(),
               scope='Same A-R EF backbone weights and spatial grid; resized analytic local positions above L16; operator replay only, no task metrics. '
                     'Single-frame surrogate repeats a pixel frame internally solely for the original tubelet kernel; this is not the historical RVM.',
               global_cap=args.global_operator_cap,rows=result))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('G:/SRTP/dataset/EchoNet-Dynamic'))
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--weights',type=Path,default=ROOT/'outputs/ar_baseline_handoff_20261116/weights')
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=6)
    p.add_argument('--history-cases',type=int,default=6);p.add_argument('--extra-per-h',type=int,default=1)
    p.add_argument('--cines',type=int,default=3);p.add_argument('--cine-frames',type=int,default=320)
    p.add_argument('--timing-frames',type=int,default=256)
    p.add_argument('--global-operator-cap',type=int,choices=(32,64,96,128),default=64)
    p.add_argument('--only',nargs='+',choices=('timing','geometry','history','operators'),default=['timing','geometry','history','operators'])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows,counts=development(a.data);dev=torch.device(a.device);torch.set_num_threads(a.threads)
    with torch.inference_mode():
        if 'geometry' in a.only:
            probe_examples(a,model(a.weights/'best_epoch_0048.pt','seg',dev),rows,counts,dev)
        if {'timing','history','operators'}&set(a.only):
            ef=model(a.weights/'best_epoch_0021.pt','ef',dev)
            if 'timing' in a.only: timing(a,ef,rows,counts,dev)
            if 'history' in a.only: history(a,ef,rows,counts,dev)
            if 'operators' in a.only: operators(a,ef,rows,counts,dev)


if __name__=='__main__': main()
