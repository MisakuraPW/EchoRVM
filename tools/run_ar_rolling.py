"""P06-S: fixed-prefix VAL diagnostics on sealed A-R and separate D weights."""
import argparse
from collections import deque
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline.artifacts import file_hash, run_lock, write_json, mark_done, verify_done
from research_pipeline.engine import csv_rows
from tools.crmae_atlas_probe import model, LOCKS
from tools.crmae_figure_atlas import opaque
from utils.final_temporal_data import _load_manifest, _prepare_video, _close, read_echo_input
from utils.final_temporal_execution import encode_window
from utils.final_temporal_streaming import _storage_bytes

FS = Path('/root/autodl-fs')
BASE = FS/'outputs_cr_stage_a/ckpt/patch8_stage_a_v1_AR/ef_l1_ft/best_epoch_0021.pt'
D = FS/'outputs_ar_gap_ft/ckpt/ar_gap_ft_dg_20261126/D/best_epoch_0012.pt'
D_SHA = '5be4a5aba7495219705ad92b9e01bd04df79f59f80545a121175bb63f12e5873'
MANIFEST = FS/'outputs_cr_spatial/manifests/dynamic_w64_h0_tasks.json'
ROOT = FS/'outputs_ar_rolling'


def frames(c, start, n, aug=None, seed=0):
    path = Path(c['path'])
    if start < 0 or start+n > c['frames'] or path.stat().st_size != c['source_bytes']:
        raise ValueError('Source changed or incomplete')
    raw = read_echo_input(path, 'gray_repeat3')
    try:
        if len(raw) != c['frames'] or raw.shape[1:3] != (112,112):
            raise ValueError('Unexpected real length or shape')
        x = np.array(raw[start:start+n], copy=True)
    finally:
        _close(raw)
    return _prepare_video(x, None, aug, seed)[0]


def trajectory(net, x, independent=False, clock=None, *, early=False):
    """Each call starts empty. E1 additionally reads at 32 and 48 real frames."""
    fifo, indices = deque(maxlen=4), deque(maxlen=4)
    state = None
    out = []
    b = net.backbone
    if x.shape[1] < (32 if early else 64) or x.shape[1] % 16:
        raise ValueError('Expected complete L16 segments')
    if clock is not None:
        torch.cuda.synchronize()
        begin = time.perf_counter()
    for end in range(16, x.shape[1]+1, 16):
        clip = x[:,end-16:end]
        if independent:
            z, _ = b.encode_current(clip, None, None)
            desc = b.frame_features(z.reshape(len(x),8,196,384)).mean(2)
        else:
            step = b.stream_clip(clip, state)
            state = step['final_state']
            desc = step['frame_outputs'].mean(2)
            del step
        fifo.append(desc)
        indices.append(end-16)
        if end >= (32 if early else 64):
            assert list(indices) == list(range(max(end-64,0),end,16))
            cache = torch.cat(list(fifo),1)
            if hasattr(net,'read_fifo'):
                if independent:
                    raise ValueError('Cannot read a state-dependent head without state')
                y = net.read_fifo(cache,state,record_end=end if x.size(1)>=128 and clock is None else None)
            else:
                y = net.head(cache,0)
            out.append(y.float()*100)
            if clock is not None:
                torch.cuda.synchronize()
                clock.append(dict(end=end,ms=1000*(time.perf_counter()-begin),
                                  persistent_bytes=_storage_bytes([state,*fifo]),
                                  peak_bytes=torch.cuda.max_memory_allocated()))
                begin = time.perf_counter()
    return torch.stack(out,1)


def compare(net, x, independent=False, timing=None):
    if timing is not None:
        torch.cuda.reset_peak_memory_stats()
    rolling = trajectory(net,x,independent,None if timing is None else timing['continuous'])
    if timing is not None:
        torch.cuda.reset_peak_memory_stats()
    reset = torch.cat([trajectory(net,x[:,i:i+64],independent,None if timing is None else timing['reset'])
                       for i in range(0,x.shape[1]-63,16)],1)
    torch.testing.assert_close(reset[:,0],rolling[:,0],atol=1e-4,rtol=0)
    if independent:
        torch.testing.assert_close(rolling,reset,atol=1e-4,rtol=0)
    return rolling,reset


def benchmark(net,x,independent):
    compare(net,x[:1,:128],independent)
    times = {'continuous':[], 'reset':[]}
    for _ in range(12):
        compare(net,x[:1,:128],independent,times)
    return times


def diagnostic(net, cases, dest, independent=False, batch=8):
    if verify_done(dest):
        return
    dest.mkdir(exist_ok=True,parents=True)
    rows = []
    t = time.perf_counter()
    for horizon in (128,192,256):
        cohort = [r for r in cases if min(256,r['frames']//64*64)==horizon]
        for offset in range(0,len(cohort),batch):
            chosen = cohort[offset:offset+batch]
            x = torch.stack([frames(r,0,horizon) for r in chosen]).cuda()
            if not rows:
                if not independent:
                    if hasattr(net,'read_fifo'):
                        standard = net([dict(video=x[0,:64],prefix_frames=0)])
                    else:
                        desc = encode_window(net.backbone,x[:1,:64])['sequences']['final']
                        standard = net.head(desc,0)
                    torch.testing.assert_close(trajectory(net,x[:1,:64])[:,0],standard*100)
                write_json(dest/'timing.json',benchmark(net,x,independent))
                if hasattr(net,'read_fifo'):
                    net.audit = {}
            roll,reset = compare(net,x,independent)
            for j,(c,a,b) in enumerate(zip(chosen,roll.tolist(),reset.tolist())):
                row = dict(case=opaque(c['patient']),target=c['ef'],fps=c['fps'],horizon=horizon)
                for k,(u,v) in enumerate(zip(a,b)):
                    row['continuous_'+str(64+k*16)] = u
                    row['reset_'+str(64+k*16)] = v
                rows.append(row)
            if offset % (batch*8)==0 or offset+batch>=len(cohort):
                status = dict(completed=len(rows),total=len(cases),seconds=time.perf_counter()-t)
                write_json(dest/'progress.json',status)
                print(dest.name,status,flush=True)
    if not rows or len(rows)!=len(cases) or len({r['case'] for r in rows})!=len(rows):
        raise ValueError('Incomplete or duplicated development rows')
    keys = sorted(set().union(*(r.keys() for r in rows)))
    csv_rows(dest/'paired.csv',[{k:r.get(k) for k in keys} for r in rows])
    files = ['timing.json','paired.csv','progress.json']
    if hasattr(net,'read_fifo'):
        write_json(dest/'attention.json',net.take_audit())
        files.append('attention.json')
    mark_done(dest,files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',required=True)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--include-deployment-reference',action='store_true')
    a = p.parse_args()
    from research_pipeline.config import safe_name
    dest = ROOT/'result'/safe_name(a.tag)/('A_smoke' if a.smoke else 'A')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with run_lock(dest),torch.inference_mode():
        manifest = _load_manifest(MANIFEST)
        assert 'test' not in manifest and len(manifest['val'])==1279
        val = sorted([c for c in manifest['val'] if c['frames']>=128],key=lambda c:opaque(c['patient']))
        assert len(val)==1131
        if a.smoke:
            val = val[:2]
        net = model(BASE,'ef',torch.device('cuda'))
        assert net.backbone.read_after_block==6
        write_json(dest/'protocol.json',dict(split='VAL',ar=LOCKS['ef'][1],d=D_SHA,precision='fp32',
                   manifest=file_hash(MANIFEST),gpu=torch.cuda.get_device_name(),batch=a.batch,
                   benchmark='warm, synchronized batch=1 x12 same first cine; allocated peak includes model and resident input; FIFO+S excludes bookkeeping',
                   positions='native L16; relative recent 0:64 C0; chronological H0 input from source frame zero'))
        diagnostic(net,val,dest/'AR',batch=a.batch)
        if a.include_deployment_reference and D.is_file():
            assert file_hash(D)==D_SHA
            d = torch.load(D,map_location='cpu',weights_only=False)
            assert d['variant']=='D' and d['epoch']==12
            net.load_state_dict(d['model'],strict=True)
            diagnostic(net,val,dest/'D',True,a.batch)


if __name__=='__main__':
    main()
