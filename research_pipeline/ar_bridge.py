"""TRAIN-only nested-tube targets for the unmodified A-R recurrent encoder."""
from copy import deepcopy
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import ar_ec, echo
from .mae_execution import active_clip_loss, supported


def nested_view(order, indices, steps, width):
    """Map student tokens to the same (tubelet, site) in the wider teacher view."""
    b, grid = order.shape
    if not 0 < indices.shape[1] // steps < width <= grid or indices.shape[1] % steps:
        raise ValueError('Invalid nested tube sizes')
    sites = order[:, :width].sort(1).values
    time = torch.arange(steps, device=order.device) * grid
    wide = (sites[:, None, :] + time[None, :, None]).flatten(1)
    mask = torch.ones(b, steps * grid, dtype=torch.bool, device=order.device)
    mask.scatter_(1, wide, False)
    positions = torch.searchsorted(wide, indices.contiguous())
    return mask, wide, positions


def spatial_error(student, teacher, positions, steps):
    b, _, dim = student.shape
    narrow = student.float().reshape(b, steps, -1, dim)
    matched = teacher.gather(1, positions[..., None].expand(-1, -1, dim)).float().reshape_as(narrow)
    x, y = narrow.mean(1), matched.mean(1)
    return 1 - F.cosine_similarity(x - x.mean(1, keepdim=True),
                                   y - y.mean(1, keepdim=True), dim=-1).mean(1)


def discrepancy(student, teacher, positions, steps, previous=None, *, spatial_pair=None):
    """Per-case centered spatial map and ordered change relative to the last clip."""
    b, _, dim = student.shape
    narrow = student.float().reshape(b, steps, -1, dim)
    a, bmap = (student, teacher) if spatial_pair is None else spatial_pair
    spatial = spatial_error(a, bmap, positions, steps)
    # The teacher estimates movement over more sites, not only the overlapping sites.
    x = narrow.mean(2)
    y = teacher.float().reshape(b, steps, -1, dim).mean(2)
    means = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    px, py = means if previous is None else previous
    temporal = 1 - F.cosine_similarity(x - px, y - py, dim=-1).mean(1)
    return spatial, temporal, means


class Trajectory:
    """One private, chronological teacher state per record; no future or label input."""

    def __init__(self, teacher, batch):
        self.teacher = teacher
        self.batch = batch
        self.state = self.means = self.previous = None
        self.totals = None
        self.taps = None

    def tap(self, student, layer, stack):
        """Each hook is local to this forward, not retained across samples or backward."""
        if not 0 < layer < len(student.blocks):
            raise ValueError('Spatial layer must precede the final block')
        self.taps = {}
        def capture(side):
            def save(module, inputs, output):
                if side in self.taps:
                    raise ValueError('Spatial block ran twice for one clip')
                self.taps[side] = F.layer_norm(output.float(), (output.shape[-1],))
            return save
        for side, net in (('student', student), ('teacher', self.teacher)):
            stack.enter_context(net.blocks[layer-1].register_forward_hook(capture(side)))

    def __call__(self, clip, encoded, order, indices, ids, active):
        if self.previous is not None and self.previous != active:
            take = torch.tensor([self.previous.index(i) for i in active], device=ids.device)
            self.state = self.state.index_select(0, take)
            self.means = tuple(x.index_select(0, take) for x in self.means)
        with torch.no_grad():
            mask, wide, pos = nested_view(order, indices, 8, 38)
            target, _ = self.teacher.encode_current(clip, mask, self.state, visible_indices=wide)
            _, self.state = self.teacher.memory(target.mean(1, keepdim=True), self.state)
        pair = None if self.taps is None else (self.taps.pop('student'), self.taps.pop('teacher'))
        spatial, temporal, self.means = discrepancy(encoded, target, pos, 8, self.means, spatial_pair=pair)
        if self.totals is None:
            self.totals = spatial.new_zeros((self.batch, 3))
        row = torch.stack((spatial, temporal, torch.ones_like(spatial)), 1)
        self.totals = self.totals.index_add(0, ids, row)
        self.previous = active

    def losses(self):
        # Like the pixel loss: normalize within each real window, then across cases.
        return (self.totals[:, :2] / self.totals[:, 2:]).mean(0).unbind()


class Bridge(echo.EchoExperiment):
    def components(self, samples):
        device = next(self.model.parameters()).device
        if next(self.teacher.parameters()).device != device:
            self.teacher.to(device)
        observer = Trajectory(self.teacher, len(samples))
        seed = self.seed + int(self.train.dataset.epoch.value) * 1000003
        with ExitStack() as stack:
            if self.calibration.get('spatial_block'):
                observer.tap(self.model, self.calibration['spatial_block'], stack)
            pixel = active_clip_loss(self.model, samples, seed, observer=observer)
        return pixel, *observer.losses()

    def loss(self, samples):
        pixel, spatial, temporal = self.components(samples)
        self.last_metrics = dict(pixel=pixel.detach(), spatial=spatial.detach(), temporal=temporal.detach())
        auxiliary = self.calibration['weight'] * (spatial + temporal) * .5
        # Keep the identical masked forward for logging and matching execution.
        return auxiliary if self.calibration.get('latent_only') else pixel + auxiliary

    def verify_frozen(self):
        from tools.run_ar_jg import signature
        key = signature(self.teacher)
        if (self.teacher.training or key != self.calibration['teacher_signature']
                or any(p.requires_grad or p.grad is not None for p in self.teacher.parameters())):
            raise ValueError('A-R400 teacher changed')
        return dict(teacher_signature=key, source=ar_ec.SOURCE)


def build(cfg, stage, source, device):
    if stage['id'] not in ('EBridge', 'ELevels', 'ELatent', 'ERelLag', 'ESeam','A01'):
        raise ValueError('Expected a nested-view SSL arm')
    ref = ar_ec.build(cfg, dict(stage, id='E0'), source, device)
    m = ref.model
    if (not supported(m) or m.memory_slots != 1 or m.memory_compression != 'mean'
            or m.token_grid != (8, 14, 14) or m.visible_spatial_tokens(0) != 19
            or m.asymmetric_mask or m.zero_decoder_history):
        raise ValueError('Expected original global A-R400')
    from .ar_rellag import RelLag, attach
    from .ar_seam import Seam
    from .ar_a01 import Future
    cls = {'ERelLag':RelLag,'ESeam':Seam,'A01':Future}.get(stage['id'],Bridge)
    exp = cls(m, ref.train, ref.val, 'mae', ref.metadata, True, False)
    exp.native_config, exp.seed, exp.epoch_offset = ref.native_config, ref.seed, ref.epoch_offset
    exp.teacher = deepcopy(m).cpu().eval().requires_grad_(False)
    if issubclass(cls,RelLag):
        attach(m,seam=cls in (Seam,Future))
    exp.calibration = cfg['model']['bridge']
    if ((stage['id'] == 'ELevels') != bool(exp.calibration.get('spatial_block'))
            or (stage['id'] == 'ELatent') != bool(exp.calibration.get('latent_only'))):
        raise ValueError('Nested-view loss and arm differ')
    if exp.calibration['source'] != ar_ec.SOURCE or not 0 < exp.calibration['weight'] <= .25:
        raise ValueError('Invalid teacher or loss weight')
    exp.pretraining_protocol = dict(ref.pretraining_protocol, bridge=exp.calibration)
    exp.metadata.update(continuation=exp.pretraining_protocol, loss=stage['id'] + ': nested spatial and temporal alignment')
    if cls is Future:
        exp.metadata['loss'] = 'A01: pixel + future delta MSE from two segmentations, consistency .25'
    elif cls is RelLag:
        exp.metadata['loss'] = 'ERelLag: pixel + fixed-lag teacher distance MSE'
    elif cls is Seam:
        exp.metadata['loss'] = 'ESeam: pixel + antisymmetric cross-boundary local change MSE'
    return exp
