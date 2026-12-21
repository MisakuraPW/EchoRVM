"""T6: change only the spatial origin during the JO part of the JR recipe."""
import numpy as np
import torch

from . import ar_jo as jo
from utils.final_temporal_data import _rng


def residue(value, positive):
    if not 0 <= value < 8:
        raise ValueError('Expected a patch8 residue')
    return value if value < 4 or (value == 4 and positive) else value-8


def offset(seed, patient, epoch):
    rng = _rng(seed, 't6-patch-origin', patient, epoch)
    values, signs = rng.integers(8, size=2), rng.integers(2, size=2)
    return tuple(residue(int(x), bool(s)) for x, s in zip(values, signs))


def translate(x, dy, dx):
    """No wraparound, no interpolation; all leading dimensions share one shift."""
    h, w = x.shape[-2:]
    y = torch.zeros_like(x)
    y[..., max(dy,0):h+min(dy,0), max(dx,0):w+min(dx,0)] = x[
        ..., max(-dy,0):h-max(dy,0), max(-dx,0):w-max(dx,0)]
    return y


def augment(row, shift):
    dy, dx = shift
    mask = row['mask']
    if mask is not None:
        moved = translate(mask, dy, dx)
        if not torch.equal(moved.sum((-2,-1)), mask.sum((-2,-1))):
            return dict(row, spatial=(0,0), fallback=True)
        row = dict(row, mask=moved)
    return dict(row, video=translate(row['video'],dy,dx), spatial=shift, fallback=False)


class Shifted(jo.Origins):
    def __getitem__(self, i):
        row = super().__getitem__(i)
        return augment(row, offset(self.base.seed, row['patient'], self.base.epoch.value))


class ShiftStream(jo.StartStream):
    audit = None

    def before_epoch(self, epoch, cfg, selection, beat):
        self.audit = super().before_epoch(epoch, cfg, selection, beat)
        self.seen = set()
        self.hist = np.zeros((8,8), dtype=np.int64)
        self.fallback = 0
        return self.audit

    def loss(self, samples):
        if self.audit is not None:
            for sample in samples:
                i = sample['sample_id']
                if i in self.seen:
                    raise ValueError('Repeated TRAIN case')
                self.seen.add(i)
                y, x = sample['spatial']
                self.hist[y%8,x%8] += 1
                self.fallback += int(sample['fallback'])
            if len(self.seen)==len(self.train):
                self.audit.update(spatial_applied=len(self.seen)-int(self.hist[0,0]),
                                  spatial_fallback=self.fallback,
                                  spatial_hist_yx=','.join(map(str,self.hist.ravel())))
        return super().loss(samples)


def build(cfg, stage, source, device):
    base = jo.js.build(cfg, stage, source, device)
    out = ShiftStream(base.model, Shifted(base.train), base.val, base.task, base.metadata, True, False)
    out.native_config = base.native_config
    out.metadata['origin'] = 'JO v1 + T6 patient/epoch patch8 translation after A4; all TRAIN masks protected'
    return out


def verify_exposure(rows, reference):
    if len(rows)!=8 or len(reference)<8:
        raise ValueError('Expected 8 complete JO epochs')
    fields = ('epoch','order_sha256','origin_sha256','window_sequence_sha256','traces','ef_reports',
              'visited_windows','observed_frames','successful_updates')
    for a,b in zip(rows, reference[:8], strict=True):
        if any(a[k]!=b[k] for k in fields):
            raise ValueError('Changed supervision, ordering or windows')
        hist = [int(x) for x in a['spatial_hist_yx'].split(',')]
        if (len(hist)!=64 or sum(hist)!=7465 or int(a['spatial_applied'])!=7465-hist[0]
                or not 0<=int(a['spatial_fallback'])<=hist[0]):
            raise ValueError('Invalid augmentation accounting')


def decision(report, arm='T6'):
    a = report['full_video']['all']
    prefix = report['prefix_cohorts']['128']
    metrics = report['metrics']
    def diff(d):
        return d[arm]-d['JR']
    main = [diff(prefix['all']['M'])] + [a[arm][k]['mae']-a['JR'][k]['mae'] for k in ('instant','last_real')]
    first = a[arm]['first']['mae']-a['JR']['first']['mae']
    low, high = (diff(prefix[key]['M']) for key in ('under50','50plus'))
    d, g = [100*(metrics[arm][k]-metrics['JR'][k]) for k in ('dice_mean','dice_global_mean')]
    ed, es = [diff(report['phase_pp'][key]) for key in ('ED','ES')]
    safe = first<=.05 and low<=.10 and high<=.05
    ef = min(main)<=-.03 and max(main)<=.01 and min(d,g)>=-.03
    seg = d>=.03 and min(g,ed,es)>=-.02 and max(main)<=.02
    return dict(split='val', candidate=bool(safe and (ef or seg)), safety=bool(safe), ef=bool(ef), seg=bool(seg),
                delta_pp=dict(M=main[0], instant=main[1], last=main[2], first=first, low=low, high=high,
                              patient=d, global_dice=g, ED=ed, ES=es))
