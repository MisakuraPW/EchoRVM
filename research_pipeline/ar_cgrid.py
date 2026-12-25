"""CGrid: TRAIN-only same-window invariance and equivariance on top of T6."""
import numpy as np
import torch
import torch.nn.functional as F

from . import ar_t6 as t6, ar_joint_stream as js


class Pairs(t6.Shifted):
    def __getitem__(self,i):
        # One draw of temporal origin and A4, before T6's zero-filled translation.
        original = t6.jo.Origins.__getitem__(self,i)
        row = t6.augment(original,t6.offset(self.base.seed,original['patient'],self.base.epoch.value))
        if row['spatial'] != (0,0):
            row['before_shift'] = original['video']
        return row


def aligned(p,q,shift):
    """Crop to the overlap, in shifted prediction coordinates."""
    dy,dx = shift
    h,w = p.shape[-2:]
    def crop(x,y0,x0):
        return x[...,max(y0,0):h+min(y0,0),max(x0,0):w+min(x0,0)]
    return crop(p,dy,dx),crop(q,-dy,-dx)


def discrepancy(p,q):
    return ((p-q).square().sum((-2,-1))/
            ((p.square()+q.square()).sum((-2,-1))+1e-6))


@torch.no_grad()
def reference(net,rows):
    # Independent stream; keep the main view's training RNG and mode untouched.
    modes = [(m,m.training) for m in net.modules()]
    device = next(net.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type=='cuda' else []):
        try:
            net.eval()
            return js.forward(net,[dict(r,video=r['before_shift']) for r in rows])
        finally:
            for m,mode in modes:
                m.training = mode


def consistency(net,rows,outputs,stats=None):
    pred,logits = outputs
    selected = [i for i,r in enumerate(rows) if 'before_shift' in r]
    if not selected:
        return None,None
    ef,seg = reference(net,[rows[i] for i in selected])
    reference_index = dict(zip(selected,ef))
    main = logits.float().softmax(1)[:,1] if logits is not None else None
    alt = seg.float().softmax(1)[:,1] if seg is not None else None
    a,b = [],[]
    pos = ref = 0
    for i,row in enumerate(rows):
        n = len(row['targets'])
        if i in reference_index:
            if pred[i] is not None:
                other = reference_index[i]
                if other.shape != pred[i].shape:
                    raise ValueError('Mismatched time axis')
                a.append(F.smooth_l1_loss(pred[i],other,beta=1.))
                if stats is not None:
                    stats['ef'].append(float((pred[i]-other).detach().abs().mean()))
            if n:
                p,q = aligned(main[pos:pos+n],alt[ref:ref+n],row['spatial'])
                b.append(discrepancy(p,q).mean())
                if stats is not None:
                    stats['seg'].append(float(discrepancy((p>.5).float(),(q>.5).float()).mean()*100))
            ref += n
        pos += n
    # Unshifted examples have zero penalty and still count in the patient denominator.
    return (sum(a)/sum(r['ef'] is not None for r in rows) if a else None,
            sum(b)/sum(bool(r['targets']) for r in rows) if b else None)


class Grid(t6.ShiftStream):
    def before_epoch(self,*args):
        report = super().before_epoch(*args)
        report.update(reference_clips=0,reference_cases=0)
        return report

    def penalties(self,rows,outputs):
        if self.audit is not None:
            for row in rows:
                if 'before_shift' in row:
                    self.audit['reference_clips'] += len(row['video'])//16
                    self.audit['reference_cases'] += 1
        return consistency(self.model,rows,outputs)


def build(cfg,stage,source,device):
    parent = js.build(cfg,stage,source,device)
    exp = Grid(parent.model,Pairs(parent.train),parent.val,parent.task,parent.metadata,True,False)
    exp.native_config = parent.native_config
    exp.grid_weights = stage.get('grid_weights',[0.,0.])
    exp.metadata['grid'] = exp.grid_weights
    return exp


def panel(exp,*,before):
    exp.train.set_epoch(0)
    net = exp.model.eval()
    stats = dict(ef=[],seg=[])
    ids = np.random.default_rng(42).permutation(len(exp.train))[:64]
    layer = [p for p in net.backbone.blocks[6].parameters() if p.requires_grad]
    sums = np.zeros((2,2))
    for start in range(0,len(ids),2):
        rows = [exp.train[int(i)] for i in ids[start:start+2]]
        with torch.set_grad_enabled(before):
            outputs = js.forward(net,rows,recompute=before)
            aux = consistency(net,rows,outputs,stats)
            if before:
                for task,(primary,secondary) in enumerate(zip(js.parts(rows,*outputs),aux)):
                    if secondary is None:
                        continue
                    for j,loss in enumerate((primary,secondary)):
                        grads = torch.autograd.grad(loss,layer,retain_graph=True)
                        sums[task,j] += float(sum(g.square().sum() for g in grads))
            del outputs,aux
    if not stats['ef'] or not stats['seg']:
        raise ValueError('Missing shifted TRAIN pairs')
    report = dict(cases=len(ids),ef_cases=len(stats['ef']),seg_cases=len(stats['seg']),
                  ef_gap_pp=float(np.mean(stats['ef'])),mask_gap_pp=float(np.mean(stats['seg'])))
    if before:
        norms = np.sqrt(sums)
        if not np.isfinite(norms).all() or norms.min()<=0:
            raise ValueError('Missing or invalid block-7 gradient')
        weights = np.minimum([1.,1.],.2*norms[:,0]/norms[:,1])
        report.update(block7_norms=norms.tolist(),weights=weights.tolist(),
                      gate=report['ef_gap_pp']>=.10 or report['mask_gap_pp']>=.5)
    return report
