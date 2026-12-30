"""MI-Anchor: manual full-cine transfer with post-AdamW shrinkage to public e400."""
import argparse
import math
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import unified_candidates as q, unified_cr as u, mi_lpft as mi

ROOT = q.FS/'mi_anchor_v1'
PREVIOUS = q.FS/'g_adapt_v1_80'
RHO = 2**(-1/(3*37))


class Anchor:
    def __init__(self,backbone,n):
        self.steps = math.ceil(n/16)
        self.total = 0
        self.weights = {k:(p,p.detach().clone()) for k,p in backbone.named_parameters()
                        if p.requires_grad and p.is_floating_point()}
        assert self.weights and all(p.dtype==torch.float32 for p,_ in self.weights.values())
        self.origin = self.fingerprint()
        self.active = set()
        self.proof = None

    @staticmethod
    def protocol():
        return dict(reference=q.SSL,rho=RHO,half_life=111,scope='backbone with gradient',
                    drift='L2(delta) / L2(public), union of active parameters in epoch')

    @staticmethod
    def qualifies(new,old):
        return mi.qualifies(new,old) and new['acc']+1/68+1e-12>=old['acc']

    def fingerprint(self):
        import hashlib
        h = hashlib.sha256()
        for k,(_,p0) in self.weights.items():
            h.update(k.encode())
            h.update(p0.cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def restore(self,report,epoch):
        assert report['origin']==self.origin and report['total']==epoch*self.steps
        assert report['steps']==self.steps and report['correction_l2']>0
        self.total = report['total']

    @torch.no_grad()
    def pull(self):
        # AdamW moments are untouched; only parameters participating in this step move.
        pairs = {k:pair for k,pair in self.weights.items() if pair[0].grad is not None}
        assert pairs
        self.active.update(pairs)
        before = [p.clone() for p,_ in pairs.values()] if self.proof is None else None
        for p,p0 in pairs.values():
            p.lerp_(p0,1-RHO)
        if before is not None:
            self.proof = torch.stack([(p-old).square().sum() for old,(p,_) in zip(before,pairs.values())]).sum().sqrt().item()
            assert math.isfinite(self.proof) and self.proof>0, 'No effective pull'
        self.total += 1

    @torch.no_grad()
    def report(self,epoch):
        assert self.total == self.steps*epoch and self.active and self.proof
        pairs = [self.weights[k] for k in sorted(self.active)]
        change = torch.stack([(p-p0).square().sum() for p,p0 in pairs]).sum()
        base = torch.stack([p0.square().sum() for p,p0 in pairs]).sum()
        relative = (change/base).sqrt().item()
        assert math.isfinite(relative) and relative>0
        result = dict(origin=self.origin,total=self.total,steps=self.steps,relative_l2=relative,
                      tensors=len(pairs),names=u.digest(sorted(self.active)),correction_l2=self.proof)
        self.active.clear()
        self.proof = None
        return result


def prior():
    # Verify the entire G-Adapt seal, but never import those weights into MI.
    root = PREVIOUS
    done = u.read(root/'COMPLETE.json')
    assert done['sha']==q.sha(root/'aggregate.tgz')
    assert all((root/k).resolve()==root.resolve()/k and q.sha(root/k)==h for k,h in done['files'].items())
    for sub in ('adapt/result','base/GEMS_LV/result','stable/result','detail/GEMS_LV/result','bi'):
        assert sub+'/DONE.json' in done['files']
    assert 'decision.json' in done['files'] and 'protocol.json' in done['files']
    plan = u.read(root/'adapt/result/plan.json')
    assert plan==u.read(root/'protocol.json')['plan'] and plan['parent']==u.source(q.V1)
    origin = u.read(root/'adapt/result/DONE.json')
    assert origin['identity']==u.digest(plan) and origin['epoch']==80
    assert origin['sha']==q.sha(root/'adapt/ckpt/epoch_0080.pt')
    parent = q.ft(root/'base/GEMS_LV/result',origin,21)
    sl = q.exit_lock(root/'stable/result','parent',parent,21)
    src = dict(original=parent,identity=sl['identity'],finetuning=sl)
    dl = q.exit_lock(root/'detail/GEMS_LV/result','source',src,21)
    assert dl==u.read(root/'bi/plan.json')['exit_lock']
    q.exit_lock(root/'bi','source',src,21)
    return done['sha']


def inputs():
    origin = u.source(q.V1)
    assert origin['sha']==q.SSL and origin['epoch']==400
    splits = u.data.cohorts(q.MI,images_only=True)
    assert u.digest([r['key'] for r in splits['train']])==u.read(q.V1/'ssl/result/plan.json')['split'][q.MI]
    summary = u.data.summary(splits)
    assert [summary[k]['cases'] for k in ('train','val','test')]==[579,68,74]
    baseline = q.V1/q.BASE[q.MI]
    plan = u.read(baseline/'plan.json')
    assert plan['split']==summary and plan['unified']==origin
    assert u.read(baseline/'VAL_LOCK.json')['identity']==u.digest(plan)
    assert ROOT.resolve()==q.FS.resolve()/ROOT.name and not ROOT.is_symlink()
    if ROOT.exists():
        assert not any(p.is_symlink() for p in ROOT.rglob('*'))
        assert not any(ROOT.iterdir()) or (ROOT/'protocol.json').is_file()
    return origin


def run():
    import fcntl
    with q.LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        parent = prior()
        q.idle()
        origin = inputs()
        ROOT.mkdir(exist_ok=True)
        u.bind(ROOT/'protocol.json',dict(parent=parent,origin=origin,arm='MI-Anchor',
               code=[u.core.file_hash(p) for p in (__file__,mi.__file__,u.__file__,u.core.__file__,q.__file__)]))
        for smoke in (True,False):
            print('MI-Anchor','smoke' if smoke else 'run',flush=True)
            mi.run(q.V1,ROOT,smoke,anchor_cls=Anchor)
            d = ROOT/('smoke' if smoke else 'formal')/'result'
            p = u.read(d/'plan.json')
            assert p['arm']=='MI-Anchor' and p['smoke']==smoke and p['unified']==origin
            assert u.read(d/'DONE.json')['identity']==u.digest(p)
            reports = [u.read(f) for f in sorted(d.glob('ft_*.json'))]
            assert reports and all(r['anchor']['total']==i*(1 if smoke else 37) and
                r['anchor']['correction_l2']>0 for i,r in enumerate(reports,1))
        h = q.seal('MI-Anchor',ROOT/'formal',origin,destination=ROOT)
        u.bind(ROOT/'COMPLETE.json',{'MI-Anchor':h})


def preflight():
    origin = inputs()
    assert u.core.file_hash(u.core.ZERO)==u.core.SHA
    net,_,_ = u.core.load_final_model(u.core.ZERO,{},42)
    net.load_state_dict(u.load(q.V1/'ssl/ckpt/epoch_0400.pt',origin['sha'],origin['identity'],400))
    anchor = Anchor(net,579)
    assert not torch.cuda.is_initialized() and anchor.steps==37
    print('CPU only; reference',anchor.origin,'rho',RHO,'prior complete',(PREVIOUS/'COMPLETE.json').exists())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','run'])
    if parser.parse_args().action=='preflight':
        preflight()
    else:
        run()
