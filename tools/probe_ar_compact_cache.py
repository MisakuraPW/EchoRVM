"""Post-training VAL-only, same C0 weights. No train-time route is changed."""
import argparse
from collections import deque
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models.video_mae import flat_sinusoid
from research_pipeline.artifacts import run_lock, verify_done, mark_done, write_json, file_hash
from research_pipeline.config import safe_name
from tools.run_ar_rolling import BASE, ROOT, MANIFEST, frames, model, opaque, trajectory
from utils.final_temporal_data import _load_manifest
from utils.final_temporal_streaming import _storage_bytes


def projected_readout(head,fifo):
    if hasattr(head,'relation') or len(fifo)!=4:
        raise ValueError('Only original C0 with four recent L16 clips')
    x = torch.cat(list(fifo),1).repeat_interleave(2,1)
    # Re-index at each read, not at insertion.
    x = head.norm(x+flat_sinusoid(x.shape[-1],64).to(x))
    return head.regress((x*head.score(x).softmax(1)).sum(1)).squeeze(-1)


@torch.inference_mode()
def run_stream(net,x,compact,audit=False,clock=None):
    if (net.training or net.backbone.frame_readout!='repeat' or net.append_boundary or
            net.backbone.tubelet_size!=2 or net.backbone.memory_read_location!='tokens' or
            x.shape[1]<64 or x.shape[1]%16):
        raise ValueError('Not original A-R C0 EF deployment')
    state, fifo, reads = None, deque(maxlen=4), []
    if clock is not None:
        torch.cuda.synchronize()
        start = time.perf_counter()
    for clip in x.split(16,1):
        result = net.backbone.stream_clip(clip,state)
        state = result['final_state']
        if audit:
            torch.testing.assert_close(result['features'].repeat_interleave(2,1),result['frame_outputs'],atol=0,rtol=0)
        fifo.append(net.head.project(result['features'].mean(2)) if compact else result['frame_outputs'].mean(2))
        del result
        if len(fifo)<4:
            continue
        if hasattr(net,'read_fifo'):
            pred = net.read_fifo(torch.cat(list(fifo),1),state,projected=compact)
        else:
            pred = projected_readout(net.head,fifo) if compact else net.head(torch.cat(list(fifo),1),0)
        reads.append(pred*100.)
        if clock is not None:
            torch.cuda.synchronize()
            clock.append(1000*(time.perf_counter()-start))
            start = time.perf_counter()
        if audit:
            footprint = _storage_bytes([state,*fifo])
            expected = (384+4*(8*64 if compact else 16*384))*4*len(x)
            if footprint!=expected:
                raise ValueError(f'Unexpected backing storage {footprint} vs {expected}')
    return torch.stack(reads,1),_storage_bytes([state,*fifo])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',required=True,type=safe_name)
    args = p.parse_args()
    base = ROOT/'result'/args.tag
    if not verify_done(base/'rolling'):
        raise RuntimeError('Wait until B1 and locked evaluations are done')
    dest = base/'compact'
    with run_lock(dest),torch.inference_mode():
        if verify_done(dest):
            return
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(2)
        m = _load_manifest(MANIFEST)
        assert 'test' not in m
        cases = sorted((r for r in m['val'] if r['frames']>=128),key=lambda c:opaque(c['patient']))[:32]
        assert len(cases)==32
        net = model(BASE,'ef',torch.device('cuda'))
        x = torch.stack([frames(c,0,128) for c in cases])
        deltas = []
        for batch in x.split(4):
            batch = batch.cuda()
            ref = trajectory(net,batch)
            full,_ = run_stream(net,batch,False,True)
            compact,_ = run_stream(net,batch,True,True)
            torch.testing.assert_close(ref,full,atol=1e-5,rtol=0)
            torch.testing.assert_close(ref,compact,atol=.0001,rtol=0)
            deltas.extend((ref-compact).abs().cpu().tolist())
        del batch
        samples = {'original':[],'compact':[]}
        bytes_per_case = {}
        for i in range(-4,len(cases)):
            video = x[i:i+1].cuda() if i>=0 else x[:1].cuda()
            for key in (list(samples) if i%2==0 else reversed(list(samples))):
                t = []
                _,bytes_per_case[key] = run_stream(net,video,key=='compact',clock=t)
                if i>=0:
                    samples[key].append(t)
        timing = {}
        for key,v in samples.items():
            a = np.array(v)
            timing[key] = dict(first_ms=np.percentile(a[:,0],[50,95]).tolist(),
                               next_ms=np.percentile(a[:,1:],[50,95]).tolist(),
                               total_ms=np.percentile(a.sum(1),[50,95]).tolist())
        out = dict(checkpoint=file_hash(BASE),cases=len(cases),reads=5,fp32=True,split='VAL',
                   selection='first 32 opaque-sorted real 128+ cases; no EF used',
                   instrumentation='CUDA synchronized batch 1, 4 warmup streams; alternating order; p50,p95',
                   absolute_max_pp=float(np.max(deltas)),absolute_mean_pp=float(np.mean(deltas)),
                   carried_tensor_bytes_only=bytes_per_case,timing=timing)
        write_json(dest/'raw.json',dict(ms=samples,absolute_delta_pp=deltas))
        write_json(dest/'summary.json',out)
        mark_done(dest,['summary.json','raw.json'])
        print(out,flush=True)


if __name__=='__main__':
    main()
