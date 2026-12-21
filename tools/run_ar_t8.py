"""T8: average three predeclared JO cycles, refit downstream stages, evaluate one stream."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline.artifacts import file_hash, run_lock, verify_done
from research_pipeline.config import safe_name, stage_config
from research_pipeline.engine import build_experiment
from tools import run_ar_t6 as shared, run_ar_jo2 as cycle, run_ar_jod as jod
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = cycle.ROOT.with_name('outputs_ar_t8')
EPOCHS = (3,4,5,6,7,8)
IDENTITY = 'f46880ec27e90b32b868f9fea2275cc7c254291d8b2d3763b52f6b5cb7510ae5'
JO2_SHA = '19c5b01e77b6581d8aec7bdd30c2147a476773f57a16a5f5f32618333c689799'
COMMON = [f for f in shared.COMMON if f!='JO2.json']+['Mean6.json','initial_val.json']
FORMAL = COMMON+[f for f in shared.FORMAL if f not in shared.COMMON]


def mean6(net, snapshots):
    params = {k for k,p in net.named_parameters() if p.requires_grad}
    template = net.state_dict()
    out = {}
    seen = []
    for epoch, state in snapshots:
        if state.keys()!=template.keys():
            raise ValueError('Different JO architecture')
        seen.append(epoch)
        for key, ref in template.items():
            x = state[key]
            if x.dtype!=ref.dtype or x.shape!=ref.shape or not torch.isfinite(x).all():
                raise ValueError('Invalid tensor: '+key)
            if key in params:
                if x.dtype!=torch.float32:
                    raise ValueError('Not a FP32 trainable parameter')
                if key not in out:
                    out[key] = x.double()
                else:
                    out[key].add_(x)
            elif key not in out:
                out[key] = x.clone()
            elif not torch.equal(out[key].flatten().view(torch.uint8),x.flatten().view(torch.uint8)):
                raise ValueError('Changed frozen tensor: '+key)
    if tuple(seen)!=EPOCHS:
        raise ValueError('Only original JO epochs 3-8 are allowed')
    for key in params:
        out[key] = out[key].div_(len(seen)).float()
    return out


def signature(weights):
    h = hashlib.sha256()
    for key,x in sorted(weights.items()):
        h.update(str((key,x.dtype,tuple(x.shape))).encode())
        h.update(x.contiguous().flatten().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def origin(net):
    summary,best,pair = cycle.sources()
    folder = jod.PARENTS['JO2']
    if not verify_done(folder):
        raise ValueError('Unsealed JO2')
    lock = read(folder/'TEST_LOCK.json')
    mean = cycle.ROOT/'ckpt'/jod.CYCLE/'mean.pt'
    if (pair!=(3,4) or summary['epoch']!=8 or summary['protocol_sha256']!=IDENTITY
            or lock!={'JO2':JO2_SHA,'JO':file_hash(best),'pair':[3,4]} or file_hash(mean)!=JO2_SHA):
        raise ValueError('Not the original JO trajectory')
    return checked_mean(net,summary,best,pair,mean,cycle.ORIGINAL/'JO/summary.json','Original JO')


def checked_mean(net,summary,best,pair,mean,summary_path,trajectory):
    # Reproduce the old FP32 half-sum exactly before constructing the new FP64 sum.
    expected,meta = cycle.averaged(net,summary,best,pair)
    load = lambda path: torch.load(path,map_location='cpu',weights_only=False)
    original = load(mean)
    if original['provenance']!=meta or not cycle.tensors_equal(expected,original['model']):
        raise ValueError('JO2 replay failed')
    del expected,original
    ref = load(best)
    stamps = {}

    def snapshots():
        for e in EPOCHS:
            path = best.with_name(f'epoch_{e:04d}.pt')
            record = summary['checkpoints'][path.name]
            sha = file_hash(path)
            if record['sha256']!=sha or record['bytes']!=path.stat().st_size:
                raise ValueError('JO digest mismatch: '+path.name)
            payload = load(path)
            if (payload['epoch']!=e or payload['identity']!=summary['protocol_sha256'] or
                    any(payload[k]!=ref[k] for k in ('version','source','source_ssl_model'))):
                raise ValueError('JO identity mismatch: '+path.name)
            stamps[path.name] = sha
            yield e,payload['model']

    state = mean6(net,snapshots())
    return state,dict(epochs=list(EPOCHS),source_sha=stamps,identity=summary['protocol_sha256'],trainable=meta['trainable'],
                      summary_sha=file_hash(summary_path),tensor_sha=signature(state),
                      old_pair_replay=True,JO2_reference_sha=file_hash(mean),
                      method=trajectory+' 3-8; trainable FP64 sum / 6 cast to FP32, frozen tensors bitwise fixed')


def prepare(tag,smoke,check):
    cfg,_ = cycle.jo.plan(tag,smoke)
    if (not verify_done(shared.report.BASE) or file_hash(shared.report.SOURCE)!=shared.report.align.SOURCE
            or read(shared.report.BASE/'TEST_LOCK.json')['JR']!=shared.report.align.SOURCE):
        raise ValueError('Unsealed JR')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if check:
        c = stage_config(cfg,cfg['stages'][0])
        exp = build_experiment(c,c['stage']['source'],torch.device('cpu'))
    else:
        exp = cycle.jo.parent.experiment(cfg)
    initial = shared.jf.jf.Refiner()
    weights,meta = origin(exp.model)
    exp.model.load_state_dict(weights,strict=True)
    exp.model.eval().requires_grad_(False)
    p = dict(tag=cfg['run']['tag'],smoke=smoke,source=meta,JR=shared.report.align.SOURCE,
             rule='No JO training or cycle search. Refit JOD, JA and JF from Mean6. Initial VAL diagnostic only.',
             gate='Same prespecified natural VAL decision as T6. Single final system; TEST after lock only.',
             code=[file_hash(__file__)]+[file_hash(m.__file__) for m in (shared,shared.t6,cycle,cycle.jo,
                   shared.decoder,shared.jd,shared.je,shared.jf,shared.jm,shared.report)])
    return cfg,p,exp,initial,weights


def run(cfg,p,exp,initial,weights,dest,ckpt):
    lock_selection(dest/'protocol.json',p)
    if shutil.disk_usage(ROOT).free<10*2**30:
        raise OSError('Need 10 GiB free')
    path = ckpt/'mean6.pt'
    if not path.exists():
        atomic_torch_save(dict(model=weights,provenance=p['source']),path)
    saved = torch.load(path,map_location='cpu',weights_only=False)
    if saved['provenance']!=p['source'] or signature(saved['model'])!=p['source']['tensor_sha']:
        raise ValueError('Different Mean6 on resume')
    meta = dict(p['source'],sha256=file_hash(path))
    lock_selection(dest/'Mean6.json',meta)
    shutil.copyfile(cycle.ORIGINAL/'JO/metrics.csv',dest/'JO.csv')
    if not (dest/'initial_val.json').exists():
        with torch.no_grad():
            rows = cycle.jo.parent.eval_rows(exp.model,exp.val,'Mean6 VAL')
            metrics = cycle.jo.jo.js.reduce(rows,cfg['stages'][0]['anchor'])[0]
        if not p['smoke'] and (metrics['ef128'],metrics['patients'],metrics['source_frames'])!=(1131,1288,2576):
            raise ValueError('Incomplete initial VAL')
        lock_selection(dest/'initial_val.json',dict(Mean6=metrics,JO2_reference=read(jod.PARENTS['JO2']/'val.json')['metrics']))
    shared.finish(exp,initial,cfg,p,meta,dest,ckpt,arm='T8',base='Mean6',common=COMMON,formal=FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=safe_name)
    args = parser.parse_args()
    cfg,p,exp,initial,weights = prepare(args.tag,args.action=='smoke',args.action=='plan')
    print(p['source'],flush=True)
    if args.action=='plan':
        return
    dest,ckpt = ROOT/'result'/p['tag'],ROOT/'ckpt'/p['tag']
    ckpt.mkdir(parents=True,exist_ok=True)
    with run_lock(dest):
        if not verify_done(dest):
            run(cfg,p,exp,initial,weights,dest,ckpt)
        elif read(dest/'protocol.json')!=p:
            raise ValueError('Different sealed study')
        if not p['smoke']:
            shared.archive(dest,FORMAL)


if __name__=='__main__':
    main()
