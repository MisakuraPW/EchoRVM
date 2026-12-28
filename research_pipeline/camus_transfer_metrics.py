"""CAMUS evaluation, patient-balanced, no per-case data in exported results."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from .camus_biplane import biplane, single_view
from .camus_transfer import paired_shape, predict
from .camus_transfer_data import CLASSES, VIEWS, fit_box


def regression(actual, estimate):
    actual, estimate = np.asarray(actual, float), np.asarray(estimate, float)
    if actual.shape != estimate.shape or not np.isfinite([actual, estimate]).all():
        raise ValueError('Invalid EF estimates')
    diff = estimate-actual
    sd = float(diff.std(ddof=1)) if len(actual) > 1 else None
    return dict(n=len(actual), mae=float(abs(diff).mean()), rmse=float(np.sqrt(np.mean(diff**2))),
                bias=float(diff.mean()), sd=sd,
                r2=float(1-np.mean(diff**2)/actual.var()) if actual.var() else None,
                pearson=float(np.corrcoef(actual, estimate)[0,1]) if actual.std() and estimate.std() else None)


def distances(a, b, spacing):
    if not a.any() or not b.any():
        return None
    x, y = [np.argwhere(v ^ binary_erosion(v))*spacing for v in (a, b)]
    uv = cKDTree(y).query(x)[0]
    vu = cKDTree(x).query(y)[0]
    return [max(np.percentile(uv,95), np.percentile(vu,95)), (uv.mean()+vu.mean())/2]


def measures(pred, true, spacing=None):
    rows = []
    for k in range(1, 4):
        a, b = pred == k, true == k
        s, hit = int(a.sum()+b.sum()), int((a & b).sum())
        rows.append((s, hit, 2*hit/s if s else 1., hit/(s-hit) if s else 1.,
                     distances(a, b, spacing) if spacing is not None else None))
    return rows


def summarize(rows, native=False):
    # Equal views and phases per patient. Global Dice instead pools counts.
    metrics = {}
    for i, name in enumerate(CLASSES):
        s, hit, dice, iou, surface = zip(*(row[i] for row in rows))
        record = dict(dice_pct=float(100*np.mean(dice)), iou_pct=float(100*np.mean(iou)),
                      global_dice_pct=200*sum(hit)/sum(s) if sum(s) else None)
        if native:
            good = [v for v in surface if v is not None]
            record.update(hd95_mm=float(np.mean(good, axis=0)[0]) if good else None,
                          assd_mm=float(np.mean(good, axis=0)[1]) if good else None,
                          empty_surface=len(rows)-len(good))
        metrics[name] = record
    macro = {key: float(np.mean([m[key] for m in metrics.values()]))
             for key in metrics['LV'] if key != 'empty_surface' and all(
                 m[key] is not None for m in metrics.values())}
    return dict(frames=len(rows), macro=macro, **metrics)


def native_masks(logits, shape, scale=1):
    y, x, h, w = (scale*n for n in fit_box(*shape, side=logits.shape[-1]//scale))
    crop = logits[:, :, y:y+h, x:x+w]
    return F.interpolate(crop, size=shape, mode='bilinear', align_corners=False).argmax(1).numpy()


def quality_summary(qualities, first, rows, labels, per_view, estimate):
    """Stratify already-computed outputs. No labels or quality metadata enter inference."""
    grades = ('Good', 'Medium', 'Poor')
    quality = np.asarray([grades.index(str(q).strip().title()) for q in qualities]).reshape(-1, 2)
    n = len(labels)
    if (len(rows) != 4*n or len(first) != 2*n or quality.shape != (n, 2)
            or per_view.shape != (n, 2) or len(estimate) != n):
        raise ValueError('Incomplete quality panel')
    patient = np.arange(n)
    view_ids = np.arange(2*n)
    panels = {
        '2CH':(quality[:,0], patient, view_ids[::2], per_view[:,0]),
        '4CH':(quality[:,1], patient, view_ids[1::2], per_view[:,1]),
        'paired_worst':(quality.max(1), patient, None, estimate),
        'views_pooled':(quality.flatten(), view_ids//2, view_ids, None),
    }
    result = []
    for scope,(values, people, views, prediction) in panels.items():
        masks = {name:values==k for k,name in enumerate(grades)}
        masks.update({'Good+Medium':values<=1, 'All':values>=0})
        for grade, mask in masks.items():
            chosen = views[mask] if views is not None else view_ids[mask.repeat(2)]
            entry = dict(scope=scope, quality=grade, patients=len(np.unique(people[mask])),
                         views=len(chosen), frames=len(chosen)*2)
            if len(chosen):
                if prediction is not None:
                    ef = regression(labels[mask], prediction[mask])
                    entry.update(EF_MAE=ef['mae'], EF_RMSE=ef['rmse'], EF_bias=ef['bias'],
                                 EF_r=ef['pearson'], EF_R2=ef['r2'])
                ed = [rows[2*i+(0 if first[i] else 1)] for i in chosen]
                es = [rows[2*i+(1 if first[i] else 0)] for i in chosen]
                seg = summarize(ed+es, True)
                macro = seg['macro']
                entry.update(mDice=macro['dice_pct'], mIoU=macro['iou_pct'],
                             HD95_mm=macro.get('hd95_mm'), ASSD_mm=macro.get('assd_mm'),
                             ED=summarize(ed)['macro']['dice_pct'], ES=summarize(es)['macro']['dice_pct'],
                             **{c:seg[c]['dice_pct'] for c in CLASSES},
                             empty_surfaces=sum(seg[c]['empty_surface'] for c in CLASSES))
            result.append(entry)
    return result


class LockedTestPairs:
    """Keep the reference in memory during a locked TEST replay. Return aggregates only."""
    def __init__(self):
        self._reference = None

    def compare(self, paths, rows, errors, view_errors):
        keys = tuple(p.stem for p in paths)
        if (len(keys) != 100 or len(set(keys)) != 100 or len(rows) != 200 or
                any(p.parent.name != 'testing' for p in paths) or
                any(a[:-4] != b[:-4] or not a.endswith('_2CH') or not b.endswith('_4CH')
                    for a,b in zip(keys[::2], keys[1::2]))):
            raise ValueError('Expected complete paired TEST views')
        # All four images and three structures follow the patient in each draw.
        dice = np.asarray([[v[2] for v in row] for row in rows]).reshape(50,4,3).mean(1)*100
        panel = dict(EF_MAE=errors, A4C_MAE=view_errors[:,1], A2C_MAE=view_errors[:,0],
                     mDice=dice.mean(1), **dict(zip(CLASSES, dice.T)))
        if any(v.shape != (50,) or not np.isfinite(v).all() for v in panel.values()):
            raise ValueError('Invalid TEST measurements')
        if self._reference is None:
            self._reference = keys, panel
            return {}
        if self._reference[0] != keys:
            raise ValueError('Mismatched TEST patient order')
        ref = self._reference[1]
        draws = np.random.default_rng(20261221).integers(50, size=(5000,50))
        result = {}
        for k, v in panel.items():
            diff = v.astype(float) - ref[k]
            result[k] = dict(n=50, baseline=float(np.mean(ref[k],dtype=float)), candidate=float(np.mean(v,dtype=float)),
                             delta=float(diff.mean()), ci95=np.quantile(diff[draws].mean(1), [.025,.975]).tolist())
        return result


@torch.no_grad()
def frozen_predictions(net,data,micro):
    net.eval()
    n = len(data.paths)
    estimates = torch.empty(n, device=data.labels.device)
    scale = 2 if data.detail else 1
    side = data.side*scale
    if data.detail != hasattr(net, 'detail'):
        raise ValueError('Mismatch between the model and the frame cache')
    outputs = torch.empty(n, 2, 4, side, side, device=data.labels.device)
    order = data.by_length
    if any(hasattr(getattr(net,'backbone',None),k) for k in ('xview','xcov')):
        if n%2 or micro%2:
            raise ValueError('XView needs both views for every patient')
        order = list(range(n))
    for i in range(0, n, micro):
        ids, x, lengths, _, _, *extra = data.batch(order[i:i+micro])
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            ef, _, logits = predict(net, x, lengths, ids, extra[0] if data.detail else None)
        estimates[ids] = ef
        outputs[ids] = logits.view(-1, 2, 4, side, side)
    if not torch.isfinite(outputs).all():
        raise RuntimeError('Nonfinite segmentation logits')
    return estimates,outputs


@torch.inference_mode()
def evaluate(net, data, micro, *, native=False, validation_rows=None, reference_fit=None, quality=False,
             test_pairs=None, frozen=None, corrected=None):
    net.eval()
    if quality and not native:
        raise ValueError('Quality analysis requires original image coordinates')
    if test_pairs is not None and (not quality or not isinstance(test_pairs, LockedTestPairs)
                                   or any(p.parent.name != 'testing' for p in data.paths)):
        raise ValueError('TEST pairs require a formal native quality replay')
    if validation_rows is not None and (not native or any(
            p.parent.name != 'validation' for p in data.paths)):
        raise ValueError('Only native VAL replay supports case-level comparisons')
    n = len(data.paths)
    scale = 2 if data.detail else 1
    side = data.side*scale
    estimates,outputs = frozen_predictions(net,data,micro) if frozen is None else frozen
    labels = data.labels.cpu().numpy()[::2]
    pred = estimates.cpu().numpy().reshape(-1, 2)
    per_view = pred
    ef = {}
    if hasattr(net, 'mono_fit'):
        view_ids = torch.arange(n, device=outputs.device) % 2
        mono = single_view(outputs.flatten(0,1), net.mono_fit, view_ids).cpu().numpy().reshape(-1,2)
        per_view = .5*(pred + mono)
        for i, v in enumerate(VIEWS):
            ef[v+'_direct'] = regression(labels, pred[:, i])
            ef[v+'_shape'] = regression(labels, mono[:, i])
    ef.update({v: regression(labels, per_view[:, i]) for i, v in enumerate(VIEWS)})
    estimate = pred.mean(1)
    ef['mean_views'] = regression(labels, estimate)
    primary = 'mean_views'
    if hasattr(net, 'geometry'):
        geometry = paired_shape(net, outputs.flatten(0,1)).cpu().numpy()
        ef['shape'] = regression(labels, geometry)
        estimate = .5*(geometry+estimate)
        primary = 'joint_biplane'
        ef[primary] = regression(labels, estimate)
    if native:
        # Worst quality of the two views defines each patient stratum.
        by_view = np.array([str(q).lower() == 'poor' for q in data.qualities]).reshape(-1,2)
        for i,v in enumerate(VIEWS):
            for key, use in [('good_medium', ~by_view[:,i]), ('poor',by_view[:,i])]:
                if use.any():
                    ef[v+'_'+key] = regression(labels[use], per_view[use, i])
        poor = by_view.any(1)
        for key, use in [('both_good_or_medium', ~poor), ('any_poor', poor)]:
            if use.any():
                ef[key] = regression(labels[use], estimate[use])
    # Geometry and every EF result above must use the original locked logits.
    if corrected is not None:
        if corrected.shape!=outputs.shape or not torch.isfinite(corrected).all() or reference_fit is not None:
            raise ValueError('Invalid segmentation-only exit')
        outputs = corrected
    if side == 112:
        hard = outputs.argmax(2).cpu().numpy()
        target = data.masks.cpu().numpy()
    else:
        # Keep the same checkpoint selection grid across input resolutions.
        small = F.interpolate(outputs.flatten(0,1), size=(112,112), mode='bilinear', align_corners=False)
        hard = small.argmax(1).cpu().numpy()
        target = data.masks.cpu().numpy() if data.detail else data.selection_masks
    seg = summarize([measures(a,b) for a,b in zip(hard.reshape(-1,112,112), target.reshape(-1,112,112))])
    result = dict(patients=n//2, ef_pp=ef, primary=primary, segmentation112=seg,
                  score=ef[primary]['mae']+.5*(100-seg['macro']['dice_pct']))
    if native:
        outputs = outputs.cpu()
        groups = {'all': [], 'ED': [], 'ES': [], '2CH': [], '4CH': []}
        for i, path in enumerate(data.paths):
            with np.load(path, allow_pickle=False) as item:
                gt, spacing = item['native'], item['spacing']
            mask = native_masks(outputs[i], gt.shape[-2:], scale)
            for j in (0, 1):
                phase = 'ED' if data.first[i] == (j == 0) else 'ES'
                row = measures(mask[j], gt[j], spacing)
                for key in ('all', phase, VIEWS[i % 2]):
                    groups[key].append(row)
        result['native'] = {k:summarize(v, True) for k,v in groups.items()}
        if quality:
            result['quality'] = quality_summary(data.qualities, data.first, groups['all'], labels,
                                                per_view, estimate)
        if test_pairs is not None:
            result['test_pairs'] = test_pairs.compare(data.paths, groups['all'], abs(estimate-labels),
                                                       abs(per_view-labels[:, None]))
        if validation_rows is not None:
            structures = np.array([[v[2] for v in row] for row in groups['all']])
            dice = structures.mean(1)
            validation_rows.update(
                length=np.array(data.lengths).reshape(-1, 2), ef=labels,
                mae=abs(estimate-labels), dice=dice.reshape(-1, 2, 2).mean(2)*100,
                per_view=abs(per_view-labels[:, None]),
                structures=structures.reshape(-1,2,2,3).mean((1,2))*100,
                poor=np.array([q.lower() == 'poor' for q in data.qualities]).reshape(-1, 2))
            if hasattr(net, 'mono_fit'):
                validation_rows.update(single_predictions=per_view,
                                       single_direct_error=abs(pred-labels[:, None]))
            if reference_fit is not None:
                reference = torch.tensor(reference_fit, dtype=torch.float32)
                shape = biplane(outputs.flatten(0,1), reference).numpy()
                validation_rows['transfer_only'] = abs(.5*(pred.mean(1)+shape)-labels)
    return result
