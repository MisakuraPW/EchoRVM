"""Independent single-view inference on an already selected CAMUS model."""
import numpy as np
import torch

from .camus_biplane import single_view
from .camus_transfer import forward, refine
from .camus_transfer_data import VIEWS
from .camus_transfer_metrics import regression


def summarize_view(labels, direct, shape, quality):
    labels, direct, shape = (np.asarray(a, float) for a in (labels, direct, shape))
    grade = np.asarray([v.strip().title() for v in quality])
    if (labels.ndim != 1 or direct.shape != labels.shape or shape.shape != labels.shape
            or grade.shape != labels.shape or not np.isin(grade, ['Good','Medium','Poor']).all()):
        raise ValueError('Invalid isolated-view panel')
    fused = .5*(direct+shape)
    groups = {}
    for key, use in [('All', np.ones(len(labels),bool)), ('Good+Medium',grade!='Poor'),
                     ('Good',grade=='Good'), ('Medium',grade=='Medium'), ('Poor',grade=='Poor')]:
        groups[key] = {name:regression(labels[use],value[use]) for name,value in
                       [('direct',direct),('fused',fused),('shape',shape)]} if use.any() else {}
    delta = np.abs(fused-labels)-np.abs(direct-labels)
    idx = np.random.default_rng(20261221).integers(len(labels),size=(5000,len(labels)))
    return dict(groups=groups, delta=float(delta.mean()),
                ci95=np.quantile(delta[idx].mean(1), [.025,.975]).tolist())


def choose_view(validation):
    return {view:'fused' if validation[view]['delta'] <= -.2 else 'direct' for view in VIEWS}


@torch.inference_mode()
def isolated(net, data, fit):
    """A model call receives just one video, never the other acquisition or its prediction."""
    net.eval()
    panels = {}
    for index, view in enumerate(VIEWS):
        preds, grades = [], []
        ids = range(index, len(data.paths), 2)
        view_id = torch.tensor([index], device=data.labels.device)
        for j in ids:
            _, x, lengths, _, _, *extra = data.batch([j])
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
                direct, logits = forward(net,x,lengths)
                if data.detail:
                    logits = refine(net,extra[0],logits,[j],x,lengths)
            shape = single_view(logits,fit,view_id)
            preds.append(torch.stack((direct,shape),1))
            grades.append(data.qualities[j])
        raw, geometry = torch.cat(preds).cpu().numpy().T
        panels[view] = summarize_view(data.labels[index::2].cpu().numpy(),raw,geometry,grades)
    return panels
