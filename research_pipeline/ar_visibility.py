"""A1/A2. Counterbalanced history on real four-clip TRAIN windows."""
import torch

from . import ar_ec, echo
from .mae_execution import active_clip_loss

CONDITIONS = ('00', '01', '10', '11')
RECIPE = dict(sites=19, shared=3, group_size=8, groups=list(CONDITIONS), far=0, near=2, target=3,
              budget='3 x4; 8 x2; 48 x1; 59 unique. Last clip and middle clip fixed across rotations.')


def plan(order, lengths, rotation=0):
    """Permute the role, not the physical indices. 00 is a reserved unseen group."""
    if order.shape != (len(lengths), 196) or rotation not in range(4):
        raise ValueError('Expected a patch8 permutation and one of four rotations')
    if any(n not in (16, 32, 48, 64) for n in lengths):
        raise ValueError('Expected 1-4 real complete clips')
    cohort = order[:, :32].reshape(-1, 4, 8)
    def group(code):
        return cohort[:, (code + rotation) % 4]
    anchor = order[:, 32:35]
    sites = torch.stack((
        torch.cat((anchor, group(2), group(3)), 1),
        torch.cat((anchor, order[:, 35:51]), 1),
        torch.cat((anchor, group(1), group(3)), 1),
        torch.cat((anchor, order[:, 51:67]), 1)), 1)
    if min(lengths) < 64:
        full = torch.tensor([n == 64 for n in lengths], device=order.device)
        sites = torch.where(full[:, None, None], sites, order[:, None, :19])
    hidden = torch.ones(len(lengths), 4, 196, dtype=torch.bool, device=order.device)
    hidden.scatter_(2, sites, False)
    return hidden[:, :, None].expand(-1, -1, 8, -1).flatten(2)


class Visibility(echo.EchoExperiment):
    def loss(self, samples):
        seed = self.seed + int(self.train.dataset.epoch.value) * 1000003
        pixel = active_clip_loss(self.model, samples, seed, mask_plan=plan)
        self.last_metrics = dict(complete_fraction=pixel.new_tensor(
            sum(len(s['video']) == 64 for s in samples) / len(samples)))
        return pixel


def build(cfg, stage, source, device):
    if stage['id'] not in ('EVisible', 'EVisibleDual'):
        raise ValueError('Unknown visibility arm')
    direct = stage['id'] == 'EVisibleDual'
    ref = ar_ec.build(cfg, dict(stage, id='E0' if direct else 'EC'), source, device)
    m = ref.model
    if (m.token_grid != (8, 14, 14) or m.visible_spatial_tokens(0) != 19 or m.memory_slots != 1
            or m.asymmetric_mask or m.zero_decoder_history == direct):
        raise ValueError('Not the A-R400 exposure policy')
    exp = Visibility(m, ref.train, ref.val, 'mae', ref.metadata, True, False)
    exp.native_config, exp.seed, exp.epoch_offset = ref.native_config, ref.seed, ref.epoch_offset
    exp.pretraining_protocol = dict(ref.pretraining_protocol, history_visibility=RECIPE)
    exp.metadata.update(continuation=exp.pretraining_protocol, loss='A1 masked pixels, same E0 case weights',
                        diagnostic='Original fixed tube reconstruction on TRAIN only; independent of selection')
    return exp
