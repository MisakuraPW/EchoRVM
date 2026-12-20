"""T3: compare ratio-only vs extra volume-scale supervision; JR deployment is unchanged."""
import argparse
import copy
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_jm, ar_t3 as t3
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_t1 as base, run_ar_je as je, run_ar_jm as jm, run_ar_jn as jn
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = je.parent.FS/'outputs_ar_t3'
COMMON = ['protocol.json','runtime.json','baseline.json','mirror.json','val.json','Espan.csv','Esize.csv']
FORMAL = COMMON + ['val_ef.csv','decision.json','TEST_LOCK.json','test.json','training.png']


def plan(tag, smoke):
    cfg, p, path, bundle = jn.plan(tag, smoke)
    if p['sha256'] != base.JOD or p['source'] != 'JOD':
        raise ValueError('Expected the pre-JA JOD source')
    del p['rho_lr']
    p['code'].extend(file_hash(f) for f in (__file__, t3.__file__, jn.__file__, base.__file__, base.t1.__file__))
    p.update(tag=tag, training='JA clean + A4 at 0 alternating, seed42, full retired mass, '
             'FP32 AdamW C0 1e-5 auxiliary 1e-3 wd .01 clip1 batch32; only C0 exported',
             Espan='patient L1 pp + .2 smoothL1(abs(u-v),-log(1-EF/100))',
             Esize='Espan + .2 smoothL1((u+v)/2,mean(log(EDV/100),log(ESV/100)))',
             aux='beta .2; TRAIN only, two true endpoints within full prefix, distinct tubelets; '
                 'missing pairs contribute zero, denominator all patients. Ratio is derived, not extra supervision.',
             gate='JR M128/instant/last_real: one <=-.03, all <=+.01; first <=+.05; '
                  'under50/50plus M <=+.10/+.05. If both eligible lower instant; Esize-Espan paired separately.')
    return cfg, p, path, bundle


def check_gradient(head, aux, cache, info, arm):
    ids = (info['frames'][:,0] >= 0).nonzero().flatten()[:32]
    if not len(ids):
        raise ValueError('No TRAIN pairs')
    device = cache['target'].device
    lengths = [cache['lengths'][i] for i in ids.tolist()]
    x = cache['tokens'][ids,0,:max(lengths)].to(device)
    span, size, _ = t3.auxiliary(head, aux, x, lengths, cache['target'][ids], info['frames'][ids],
                                  info['size'][ids] if arm == 'Esize' else None)
    result = {}
    for k, loss in [('span',span), ('size',size)]:
        if not loss.requires_grad:
            continue
        grads = torch.autograd.grad(loss, [head.project.weight, aux.weight], retain_graph=True)
        norms = [float(g.norm()) for g in grads]
        if not np.isfinite(norms).all() or min(norms) <= 0:
            raise ValueError('Disconnected auxiliary '+k)
        result[k] = dict(project=norms[0], auxiliary=norms[1])
    if set(result) != ({'span','size'} if arm == 'Esize' else {'span'}):
        raise ValueError('Incomplete gradient audit')
    return result


def fit(net, cache, val, info, arm, dest, ckpt, p):
    device = cache['target'].device
    head = copy.deepcopy(net.ef).requires_grad_(True)
    head.history_type.requires_grad_(False)
    aux = t3.predictor().to(device)
    gradients = check_gradient(head, aux, cache, info, arm)
    weights = [w for w in head.parameters() if w.requires_grad]
    opt = torch.optim.AdamW([dict(params=weights,lr=1e-5),dict(params=aux.parameters(),lr=.001)],
                            weight_decay=.01)
    last = ckpt/(arm+'_last.pt')
    history, best, bad = [], None, 0
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['protocol'] != p or state['arm'] != arm:
            raise ValueError('Incompatible T3 checkpoint')
        head.load_state_dict(state['head'])
        aux.load_state_dict(state['aux'])
        opt.load_state_dict(state['opt'])
        history, best, bad = state['history'], state['best'], state['bad']
    n = len(cache['lengths'])
    for epoch in range(len(history)+1, 2 if p['smoke'] else 17):
        if bad >= 5:
            break
        start = time.perf_counter()
        head.train()
        sums = torch.zeros(3, device=device)
        pairs = 0
        order, phase = je.epoch_order(n, epoch)
        for step, ids in enumerate(order.split(32), 1):
            opt.zero_grad(set_to_none=True)
            loss, terms, valid = t3.objective(head, aux, cache, info, ids, phase, arm)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([*weights, *aux.parameters()], 1., error_if_nonfinite=True)
            if step == 1 and (not norm > 0 or any(w.grad is None for w in weights)):
                raise ValueError('Disconnected C0')
            opt.step()
            sums += terms * len(ids)
            pairs += valid
            if step == 1 or step % 80 == 0:
                print(arm, epoch, step, loss.item(), norm.item(), 'pairs', pairs, flush=True)
        if pairs != info['audit']['reasons']['paired']:
            raise ValueError('Pair exposure mismatch')
        train_time = time.perf_counter()-start
        ef, span, size = (sums/n).tolist()
        pred = je.predictions(head.eval(), val, 'all', device)
        metrics = je.metrics(pred, val['target'].cpu().numpy())
        if not np.isfinite([ef,span,size,*metrics.values()]).all():
            raise ValueError('Nonfinite T3 metric')
        history.append(dict(epoch=epoch, patients=n, pairs=pairs, updates=step, augmented=int(phase.sum()),
                            order_sha=hashlib.sha256(order.numpy().tobytes()+phase.numpy().tobytes()).hexdigest(),
                            ef=ef, span=span, size=size, loss=ef+.2*(span+size),
                            train_seconds=train_time, seconds=time.perf_counter()-start, **metrics))
        print(arm, history[-1], flush=True)
        if best is None or metrics['M'] < best['M']:
            best = dict(epoch=epoch, M=metrics['M'], head=copy.deepcopy(head.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=p, arm=arm, head=head.state_dict(), aux=aux.state_dict(),
                               opt=opt.state_dict(), history=history, best=best, bad=bad), last)
        csv_rows(dest/(arm+'.csv'), history)
    csv_rows(dest/(arm+'.csv'), history)
    path = ckpt/(arm+'.pt')
    if not path.exists():
        atomic_torch_save(dict(source=base.JOD, epoch=best['epoch'], arm=arm, head=best['head']), path)
    lock = dict(epoch=best['epoch'], M=best['M'], epochs=len(history), sha256=file_hash(path),
                initial_aux_gradients=gradients)
    exported = base.load_head(net, arm, ckpt, lock)
    if any(not torch.equal(v, best['head'][k].to(device)) for k,v in exported.state_dict().items()):
        raise ValueError('T3 stripped export mismatch')
    if je.signature(exported) == je.signature(net.ef) or je.signature(aux) == je.signature(t3.predictor()):
        raise ValueError('Head or auxiliary did not update')
    return lock


def train(net, tr, va, aug, info, dest, ckpt, p):
    views = [je.Prefix(tr,192), je.Prefix(tr,192,aug)]
    runtime = je.tune(net, views[0])
    write_json(dest/'runtime.json', runtime)
    val = je.extract(net,[je.Prefix(va,128)],runtime,'val')
    cache = je.extract(net,views,runtime,'train')
    old = read(jn.jr.JA/'baseline.json')['train']
    if not p['smoke'] and any(cache['info'][k] != old[k] for k in ('n','real_clips','reads','views','bytes')):
        raise ValueError('Unmatched JA exposure')
    write_json(dest/'baseline.json', dict(coverage=info['audit'], train=cache['info'], val=val['info']))
    return {k: fit(net,cache,val,info,k,dest,ckpt,p) for k in t3.ARMS}


def plot(dest, locks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,4,figsize=(14,3.5),layout='constrained')
    previous = None
    for arm, color in zip(t3.ARMS, ['#006b70','#bb5020']):
        rows = jm.table(dest/(arm+'.csv'))
        if int(min(rows,key=lambda r:float(r['M']))['epoch']) != locks[arm]['epoch']:
            raise ValueError('Incorrect T3 epoch')
        if previous and any(a['order_sha'] != b['order_sha'] for a,b in zip(previous,rows)):
            raise ValueError('Different schedules')
        previous = rows
        for ax,k,title in zip(axes,['ef','span','size','M'],['EF L1 (pp)','Span loss','Scale loss','VAL M128 (pp)']):
            if k=='size' and arm=='Espan':
                continue
            ax.plot([int(r['epoch']) for r in rows], [float(r[k]) for r in rows], 'o-',color=color,label=arm)
            ax.axvline(locks[arm]['epoch'],ls=':',color=color)
            ax.set(title=title,xlabel='Epoch')
    axes[0].legend()
    fig.savefig(dest/'training.png', dpi=150)
    plt.close(fig)


def run(cfg, p, path, bundle, dest, ckpt):
    smoke = p['smoke']
    torch.manual_seed(42)
    torch.set_num_threads(2)
    exp = jm.experiment(cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = exp.model.cuda().eval().requires_grad_(False)
    je.jod.jo.load_net(net,path)
    mp = cfg['data']['ef_recipe']['data']['manifest']
    manifest = je._load_manifest(mp)
    tr, va = [manifest[k][:32 if smoke else None] for k in ('train','val')]
    if ('test' in manifest or len({c['patient'] for c in tr+va}) != len(tr)+len(va)
            or (not smoke and (len(tr),len(va)) != (7427,1279))):
        raise ValueError('Development population mismatch')
    aug, per_frame, preset = je.build_echo_augment_config(cfg['data']['seg_recipe']['data']['augmentation'],112)
    p.update(frozen=je.signature(net), manifest=file_hash(mp), augmentation=preset, aux_init=je.signature(t3.predictor()))
    prior = read(jn.jr.JA/'protocol.json')
    if per_frame or any(p[k] != prior[k] for k in ('frozen','manifest','augmentation')):
        raise ValueError('Wrong JA training inputs')
    info = t3.supervision(tr, t3.training_sizes(Path(manifest['root'])/'FileList.csv', tr))
    p['coverage'] = info['audit']
    if not smoke and info['audit']['reasons'].get('paired') != 7319:
        raise ValueError(('Unexpected TRAIN pair count', info['audit']))
    lock_selection(dest/'protocol.json',p)
    lock = dest/'TEST_LOCK.json'
    if smoke and lock.exists():
        raise ValueError('Smoke/formal collision')
    locks = read(lock)['heads'] if lock.exists() else train(net,tr,va,aug,info,dest,ckpt,p)
    heads = {k: base.load_head(net,k,ckpt,locks[k]) for k in t3.ARMS}
    if je.signature(net) != p['frozen'] or any(v.grad is not None for v in net.parameters()):
        raise ValueError('JOD changed')
    net.cpu()
    stream = ar_jm.load(bundle,'cuda')
    frozen = je.signature(stream)
    x = jm.frames(next(c for c in manifest['train'] if c['frames'] >= 192),0,192)[None].cuda()
    write_json(dest/'mirror.json',base.mirror(stream,heads,x))
    if not smoke:
        plot(dest,locks)
        lock_selection(lock,dict(JR=p['JR']['JR'],heads=locks))
    anchor = cfg['stages'][0]['anchor']
    if not (dest/'val.json').exists():
        base.evaluate(stream,heads,exp.val,anchor,dest,'val',locks,smoke,compare_heads=True)
    if not smoke:
        base.formal_test(cfg,exp,stream,heads,anchor,dest,locks,ckpt,arms=t3.ARMS,compare_heads=True)
    if frozen != je.signature(stream):
        raise ValueError('JR changed')
    mark_done(dest,COMMON if smoke else FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','smoke','run'])
    parser.add_argument('--tag', type=safe_name, required=True)
    args = parser.parse_args()
    smoke = args.action == 'smoke'
    tag = args.tag + ('_smoke' if smoke else '')
    cfg, p, path, bundle = plan(tag,smoke)
    if args.action == 'plan':
        print(p)
        return
    dest, ckpt = ROOT/'result'/tag, ROOT/'ckpt'/tag
    with run_lock(dest):
        if not verify_done(dest):
            run(cfg,p,path,bundle,dest,ckpt)
        elif read(dest/'protocol.json')['smoke'] != smoke:
            raise ValueError('Smoke/formal collision')
        if not smoke:
            base.archive(dest,FORMAL)


if __name__ == '__main__':
    main()
