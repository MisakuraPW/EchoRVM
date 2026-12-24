"""B1/C1/C2: analytic TRAIN diagnostics only. No selected checkpoint or TEST invocation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_ec, ar_sharing as sharing, ar_jm as live
from research_pipeline.artifacts import digest, file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_t6 as t6, run_ar_t11 as ref
from tools import run_ar_ec as ec, run_ar_ec_probes as probes
from tools.run_ar_extension import source
from tools.run_ar_t1 import archive
from tools.run_patch8_stage_a import read, lock_selection

ROOT = t6.ROOT.with_name('outputs_cr_sharing')
FILES = ['protocol.json','layers.json','transfer.json','updates.csv']


def prepare(smoke, device):
    cfg, p = t6.plan('cr_shared_diagnostics', False)
    stage = cfg['stages'][0]
    bundle = t6.t6.build(cfg, stage, stage['source'], device)
    ds = bundle.train.base
    ds.aug = None
    eligible = [i for i, (_, ts, n, pad) in enumerate(ds.records)
                if n == 128 and not pad and len(ts) == 2 and ds.labels[i] is not None
                and ds.cases[i]['frames'] >= 128 and max(ts) < 128]
    n, m, pairs, size = (24, 8, 1, 2) if smoke else (1280, 320, 32, 8)
    count = n+m+pairs*2*size
    if not ds.train or len(eligible) < count:
        raise ValueError('Missing TRAIN pairs')
    order = np.random.default_rng(551).choice(eligible, count, replace=False)
    if len({ds.records[i][0] for i in order}) != count:
        raise ValueError('Repeated TRAIN patients')
    sources = dict(AR400=ec.SOURCE, EBridge=source('ar_bridge_20261224','EBridge'))
    if (file_hash(ec.SOURCE)!=ar_ec.SOURCE or file_hash(ref.CKPT/'T6.pt')!=ref.SOURCE
            or not verify_done(ref.BASE) or file_hash(ref.BASE/'DONE.json')!=ref.SEAL
            or file_hash(ref.CKPT/'mean.pt')!=read(ref.BASE/'JO2.json')['sha256']):
        raise ValueError('Wrong shared sources')
    protocol = dict(smoke=smoke, eligible=len(eligible), seed=551,
        split='TRAIN only. Independent slices within TRAIN, not unseen-data estimates. No trained comparison arm.',
        source=dict(C12=p['source'], JO2=file_hash(ref.CKPT/'mean.pt'), T6=ref.SOURCE,
                    **{k:file_hash(path) for k,path in sources.items()}),
        selection=digest([ds.records[i][0] for i in order]), code=[file_hash(__file__), file_hash(sharing.__file__)],
        fitting=n, scoring=m, gradient_batch_pairs=pairs, side=size,
        design='C1: frozen TRAIN ridge, same patient folds. EF: feature mean and time SD over 128 frames. '
               'Patch: continuous foreground fraction at 32 random sites per tracing. S has no patch field. '
               'Read=identity at the first clip. B1: C is projected recent descriptor moments; H is the '
               'actual retired pool before clip 8. S4/S8 are outgoing global states. Not independent pathways. '
               'C2: soft Dice or EF absolute errors according to JO. Evaluate an RMS 1e-5 gradient step of one '
               'parameter group on disjoint patients; positive % means increased loss, not AdamW convergence.')
    return bundle, ds, order, sources, protocol


def run(dest, smoke):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    exp, ds, order, sources, p = prepare(smoke, 'cuda')
    lock_selection(dest/'protocol.json', p)
    n, end = p['fitting'], p['fitting']+p['scoring']
    size = p['side']
    def get(ids):
        rows = [ds[int(i)] for i in ids]
        if any(len(r['video'])!=128 or r['frame_indices'][-1]!=127 for r in rows):
            raise ValueError('All inputs must be genuine equal prefixes')
        return rows
    def features():
        for lo in range(0,end,8):
            yield get(order[lo:lo+8])
    def batches():
        for lo in range(end,len(order),2*size):
            yield get(order[lo:lo+size]), get(order[lo+size:lo+2*size])
    if not (dest/'layers.json').exists():
        out = {}
        for key, path in sources.items():
            net = probes.frozen(path)
            out[key] = sharing.study(net,features(),n,'cuda')
            print(key, 'C1', out[key]['L12'],flush=True)
            del net
        shared = live.load(ref.CKPT/'T6.pt','cuda')
        out['T6'] = sharing.study(shared.backbone,features(),n,'cuda',shared.ef)
        del shared
        write_json(dest/'layers.json',out)
    rows = []
    net = exp.model.eval()
    for name in ('C12','JO2'):
        if name=='JO2':
            net.load_state_dict(torch.load(ref.CKPT/'mean.pt',map_location='cpu',weights_only=False)['model'],
                                strict=True)
        before = probes.signature(net)
        rows.extend(sharing.transfer(net,batches(),name))
        if before!=probes.signature(net):
            raise ValueError('Finite step did not restore original tensors')
    if len(rows)!=p['gradient_batch_pairs']*12:
        raise ValueError('Incomplete transfer')
    csv_rows(dest/'updates.csv',rows)
    write_json(dest/'transfer.json',sharing.transfer_stats(rows))
    mark_done(dest,FILES)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['smoke','diagnose'])
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    dest = ROOT/'result'/(args.tag+('_smoke' if smoke else ''))
    with run_lock(dest):
        if not verify_done(dest):
            run(dest,smoke)
        if not smoke:
            archive(dest,FILES)
