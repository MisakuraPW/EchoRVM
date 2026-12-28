"""T6 short-cine transfer: one recurrent encoding for EF and both endpoint masks."""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.video_mae import flat_sinusoid
from .ar_jm import load
from .camus_augment import augment
from .camus_biplane import biplane, contraction_loss, contrast_loss, pair_order, single_view
from .camus_detail import ContourDetail, local_motion
from .camus_transfer_data import VIEWS, resize


def phase_resample(video, lengths, size=32):
    """Uniformly cover the supplied interval. No phase labels or padded values are used."""
    if size < 2 or not lengths or min(lengths) < 2 or max(lengths) > video.shape[1]:
        raise ValueError('Invalid half-cine extent')
    last = torch.as_tensor(lengths, device=video.device)[:, None] - 1
    # Integer numerator fixes both ends exactly, including very short clips.
    numer = last * torch.arange(size, device=video.device)[None]
    left = numer // (size-1)
    right = torch.minimum(left + 1, last)
    frac = ((numer % (size-1)).to(video.dtype) / (size-1))[:, :, None, None]
    row = torch.arange(len(video), device=video.device)[:, None]
    return torch.lerp(video[row, left], video[row, right], frac)


def varied_lengths(lengths, seed=None):
    """Use the maximum supported stretch for the memory probe; draw once per cine per epoch."""
    intervals = np.asarray(lengths) - 1
    scale = 1.2 if seed is None else np.random.default_rng(seed).uniform(.8, 1.2, len(lengths))
    return (np.rint(intervals*scale).astype(int)+1).tolist()


def vary_pace(video, lengths, generator, durations=None):
    """Warp the interior of the observed interval without synthesizing new images."""
    if not lengths or min(lengths) < 2 or max(lengths) > video.shape[1] or len(video) != len(lengths):
        raise ValueError('Invalid cine lengths for pace variation')
    source = torch.as_tensor(lengths, device=video.device)[:, None] - 1
    last, width = source, video.shape[1]
    if durations is not None:
        if len(durations) != len(lengths) or min(durations) < 2:
            raise ValueError('Invalid target cine lengths')
        last = torch.as_tensor(durations, device=video.device)[:, None] - 1
        width = math.ceil(max(durations)/16)*16
    t = torch.minimum(torch.arange(width, device=video.device)[None], last)
    rate = torch.rand((len(video), 1), device=video.device, generator=generator) * .8 - .4
    # The continuous map has slope in [0.6, 1.4] and fixes both endpoints.
    src = t + rate * t * (last - t) / last
    if durations is not None:
        src = src * source / last
    src = src.round().long()
    return video[torch.arange(len(video), device=video.device)[:, None], src]


def fractional_targets(native):
    """Rasterize foreground channels independently in the image's letterbox."""
    if native.ndim != 3 or len(native) != 2:
        raise ValueError('Expected two native masks')
    fg = native[:, None] == np.arange(1, 4)[None, :, None, None]
    channels = fg.reshape(-1, *native.shape[-2:]).astype(np.float32)
    return resize(channels, scale=2).reshape(2, 3, 224, 224).astype(np.float16)


class Cines:
    """The development data fit on a single GPU in fp16, without the native masks."""
    def __init__(self, paths, device, sampling='native', regularize=False, pace=False, area_targets=False,
                 duration=False):
        if sampling not in ('native', 'phase32'):
            raise ValueError('Unsupported temporal sampling')
        self.sampling = sampling
        if area_targets and regularize:
            raise ValueError('Area targets require integer translations only')
        if (regularize or pace or area_targets) and any(p.parent.name != 'training' for p in paths):
            raise ValueError('Regularization is only available for training views')
        if pace and sampling != 'native':
            raise ValueError('Pace variation requires native sampling')
        if duration and not pace:
            raise ValueError('Duration changes require pace variation')
        self.pace_rng = torch.Generator(device=device) if pace else None
        self.regularize = regularize
        self.paths = paths
        self.lengths, self.qualities, self.first, self.stamps = [], [], [], []
        videos, masks, labels, selection = [], [], [], []
        frames2x, targets2x, fractions = [], [], []
        for i, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as d:
                view = VIEWS[i % 2]
                if str(d['view']) != view or not path.stem.endswith('_' + view):
                    raise ValueError('Missing or misordered CAMUS view')
                videos.append(d['video'])
                masks.append(d['masks'])
                if area_targets:
                    if 'end_targets' not in d.files or videos[-1].shape[-1] != 112:
                        raise ValueError('Area targets require the 224 detail cache')
                    fractions.append(fractional_targets(d['native']))
                if 'end_images' in d.files:
                    frames2x.append(d['end_images'])
                    targets2x.append(d['end_targets'])
                if videos[-1].shape[-1] != 112:
                    selection.append(resize(d['native'], mask=True))
                labels.append(float(d['ef']))
                self.lengths.append(len(videos[-1]))
                self.qualities.append(str(d['quality']))
                self.first.append(bool(d['ed_first']))
                self.stamps.append(str(d['stamp']))
            if i % 2 and (paths[i-1].stem[:-4] != path.stem[:-4] or labels[-2] != labels[-1]):
                raise ValueError('CAMUS patient or EF mismatch')
        if len(paths) % 2:
            raise ValueError('Unpaired views')
        self.labels = torch.tensor(labels, device=device)
        self.direct_targets = None
        self.masks = torch.as_tensor(np.stack(masks), device=device)
        self.side = self.masks.shape[-1]
        self.detail = bool(frames2x)
        self.fractions = torch.as_tensor(np.stack(fractions), device=device) if area_targets else None
        if self.detail:
            if len(frames2x) != len(paths):
                raise ValueError('Incomplete detail cache')
            self.frames2x = torch.as_tensor(np.stack(frames2x), device=device)
            self.targets2x = torch.as_tensor(np.stack(targets2x), device=device)
        self.selection_masks = np.stack(selection) if selection else None
        length = math.ceil(max(self.lengths)/16)*16
        self.video = torch.empty(len(paths), length, self.side, self.side, dtype=torch.float16, device=device)
        for i, v in enumerate(videos):
            self.video[i, :len(v)] = torch.as_tensor(v, device=device)
            if len(v) < length:
                self.video[i, len(v):] = self.video[i, len(v)-1:len(v)]
        self.by_length = sorted(range(len(paths)), key=lambda i: -self.lengths[i])
        self.durations = varied_lengths(self.lengths) if duration else None

    def batch(self, ids, train=False):
        varying = train and self.durations is not None
        active = self.durations if varying else self.lengths
        ids = sorted(ids, key=lambda i: -active[i])
        lengths = [active[i] for i in ids]
        original = [self.lengths[i] for i in ids]
        idx = torch.tensor(ids, device=self.labels.device)
        x = self.video[idx, :math.ceil(max(original)/16)*16].float()
        y = self.masks[idx]
        if self.sampling == 'phase32':
            x = phase_resample(x, lengths)
            lengths = [32]*len(ids)
        extra = (self.frames2x[idx].float(), self.targets2x[idx]) if self.detail else ()
        if train:
            if self.fractions is not None:
                extra += (self.fractions[idx],)
            if self.pace_rng is not None:
                x = vary_pace(x, original, self.pace_rng, lengths if varying else None)
            x, y, *extra = translate(x, y, *extra)
            if self.regularize:
                x, y, *extra = augment(x, y, *extra)
        return (ids, x, lengths, self.labels[idx], y.flatten(0, 1).long(),
                *(t.flatten(0,1) for t in extra))


def _move(t, offset):
    n, _, h, w = t.shape
    grid = torch.arange(h*w, device=t.device)
    yy = grid[None] // w - offset[:, 0:1]
    xx = grid[None] % w - offset[:, 1:2]
    valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    indices = (yy*w + xx).clamp(0, h*w-1)
    flat = t.flatten(2).gather(2, indices[:,None].expand(n, t.shape[1], -1))
    return (flat * valid[:,None]).view_as(t)


def translate(x, y, images=None, targets=None, fractions=None):
    """One integer translation per cine. Reject moves truncating any annotated foreground."""
    offset = torch.randint(-4, 4, (len(x), 2), device=x.device)
    a = _move(y, offset)
    ok = ((a > 0).sum((1,2,3)) == (y > 0).sum((1,2,3)))[:, None, None, None]
    extra = ()
    if images is not None:
        b = _move(targets, 2*offset)
        ok &= ((b > 0).sum((1,2,3)) == (targets > 0).sum((1,2,3)))[:,None,None,None]
        extra = torch.where(ok, _move(images, 2*offset), images), torch.where(ok, b, targets)
        if fractions is not None:
            channels = fractions.flatten(1, 2)
            shifted = torch.where(ok, _move(channels, 2*offset), channels)
            extra += (shifted.view_as(fractions),)
    return torch.where(ok, _move(x, offset), x), torch.where(ok, a, y), *extra


def expand_seg(seg):
    """Split background log mass across background, myocardium and LA, preserving LV odds."""
    old = seg.head
    p = seg.patch_size**2
    if old.out_features != 2*p:
        raise ValueError('Expected the T6 two-class patch decoder')
    head = nn.Linear(old.in_features, 4*p).to(old.weight)
    with torch.no_grad():
        head.weight.copy_(old.weight.view(p, 2, -1)[:, [0, 1, 0, 0]].reshape_as(head.weight))
        b = old.bias.view(p, 2)[:, [0, 1, 0, 0]]
        b[:, [0, 2, 3]] -= math.log(3)
        head.bias.copy_(b.flatten())
    seg.head = head
    seg.num_classes = 4


def spatial_positions(pos, frames, old, new):
    """Resize spatial positions separately in each tubelet; never interpolate along time."""
    if pos.ndim != 3 or pos.shape[:2] != (1, frames*old*old):
        raise ValueError('Position grid does not match the transferred model')
    x = pos.detach().reshape(frames, old, old, -1).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(new,new), mode='bicubic', align_corners=False)
    x = x.permute(0, 2, 3, 1).reshape(1, frames*new*new, -1)
    return nn.Parameter(x) if isinstance(pos, nn.Parameter) else x


def adapt_grid(net, side):
    enc, seg = net.backbone, net.seg
    if side == enc.img_size:
        return
    t, old, width = enc.token_grid
    if old != width or side % seg.patch_size or old != seg.grid_size:
        raise ValueError('Unsupported spatial grid')
    new = side//seg.patch_size
    enc.pos_embed = spatial_positions(enc.pos_embed, t, old, new)
    seg.pos_embed = spatial_positions(seg.pos_embed, 1, old, new)
    enc.img_size, seg.grid_size = side, new
    enc.patch_embed.grid_size = (t, new, new)
    enc.patch_embed.num_patches = t*new*new


def model(source, device, side=112, geometry=None, detail=False, align_tail=False, mono_fit=None,
          view_detail=False, deep_detail=False, transverse=False, motion_detail=False, token_detail=False,
          plane_context=False, xview=False, cbalance=False, xcov=False):
    if plane_context and not (detail and deep_detail and view_detail):
        raise ValueError('Plane conditioning requires deep view refinement')
    if token_detail and not (detail and deep_detail):
        raise ValueError('Token projection requires a deep detail head')
    if motion_detail and not (detail and align_tail):
        raise ValueError('Local motion requires aligned endpoint clips and a detail head')
    if (view_detail or deep_detail) and not detail:
        raise ValueError('View-specific or deep output requires the detail head')
    if transverse and geometry is None:
        raise ValueError('Transverse readout requires paired calibration')
    net = load(source)
    net.align_tail = align_tail
    net.transverse = transverse
    adapt_grid(net, side)
    expand_seg(net.seg)
    net.requires_grad_(True).train()
    # The short-cine readout has no separate history token.
    net.ef.history_type.requires_grad_(False)
    if geometry is not None:
        net.register_buffer('geometry', torch.tensor(geometry, dtype=torch.float32))
    if mono_fit is not None:
        if geometry is None:
            raise ValueError('Single-view training is auxiliary to the biplane model')
        net.register_buffer('mono_fit', torch.tensor(mono_fit, dtype=torch.float32))
    if detail:
        net.detail = ContourDetail(view_detail=view_detail, deep=deep_detail, motion=motion_detail,
                                   token_dim=net.seg.encoder_to_decoder.in_features if token_detail else None,
                                   plane_context=plane_context)
    if xview:
        from .camus_transfer_xview import condition
        net.backbone.xview = condition()
    if xcov:
        from .camus_transfer_xcov import Covariance
        with torch.random.fork_rng(devices=[]):
            net.backbone.xcov = Covariance()
    if cbalance:
        from models.phase_balance import install
        install(net.ef)
    return net.to(device)


def from_protocol(source, device, protocol):
    return model(source, device, side=protocol.get('side',112), geometry=protocol.get('geometry_fit'),
                 detail=protocol.get('detail',False), align_tail=protocol.get('align_tail',False),
                 mono_fit=protocol.get('mono_fit'), view_detail=protocol.get('view_detail',False),
                 deep_detail=protocol.get('deep_detail',False), transverse=protocol.get('transverse',False),
                 motion_detail=protocol.get('motion_detail',False), token_detail=protocol.get('token_detail',False),
                 plane_context=protocol.get('plane_context',False),xview=protocol.get('xview',False),
                 cbalance=protocol.get('cbalance',False),xcov=protocol.get('xcov',False))


def paired_shape(net, logits):
    return biplane(logits, net.geometry, transverse=getattr(net,'transverse',False))


def refine(net, image, coarse, ids, video=None, lengths=None, tokens=None):
    motion = None
    if hasattr(net.detail, 'motion'):
        if video is None or lengths is None or len(video) != len(ids):
            raise ValueError('Missing cines for local motion')
        motion = local_motion(video, lengths)
    if not getattr(net.detail, 'view_detail', False) and motion is None and not hasattr(net.detail, 'lateral'):
        return net.detail(image, coarse)
    # Cines checks 2CH,4CH pairs on disk, but length sorting mixes them in a batch.
    views = torch.as_tensor(ids, device=coarse.device).remainder(2).repeat_interleave(2)
    return net.detail(image, coarse, views, motion, tokens)


def read_ef(head, sequence, lengths):
    if hasattr(head,'balance'):
        with torch.autocast(sequence.device.type,enabled=False):
            z = head.project(sequence.float())
            x,a = head.balance.moments(head,z,flat_sinusoid(64,z.size(1)).to(z))
            age = lengths[:,None]-torch.arange(z.size(1),device=z.device)
            weight = a.masked_fill(((age<1)|(age>64))[...,None],-torch.inf).softmax(1)
            return head.balance.predict(head,(x*weight).sum(1))
    h = head.project(sequence)
    h = head.norm(h + flat_sinusoid(h.shape[-1], h.shape[1]).to(h))
    t = torch.arange(h.shape[1], device=h.device)[None]
    valid = (t < lengths[:, None]) & (t >= lengths[:, None]-64)
    weights = head.score(h).float().masked_fill(~valid[:, :, None], -torch.inf).softmax(1)
    return head.regress((h.float()*weights).sum(1)).squeeze(-1).float()*100


def aligned_clip(x, lengths, t):
    """End a partial final clip at the actual last frame, using real past frames on the left."""
    if t == 0:
        return x[:, :16], None
    padding = (t + 16 - lengths).clamp(min=0, max=15)
    positions = t + torch.arange(16, device=x.device)[None] - padding[:, None]
    view = torch.arange(len(x), device=x.device)[:, None]
    return x[view, positions], padding


def forward(net, x, lengths, *, return_planes=False, terminals=None, context=None, bank=None):
    """Longest first. Retired rows are never passed to the next recurrent step."""
    if sorted(lengths, reverse=True) != lengths or len(x) != len(lengths) or min(lengths) < 2:
        raise ValueError('Bad CAMUS batch')
    count = len(x)
    ll = torch.tensor(lengths, device=x.device)
    state, chunks, ends = None, [], []
    for t in range(0, lengths[0], 16):
        k = sum(n > t for n in lengths)
        clip, offset = x[:k, t:t+16], None
        if getattr(net, 'align_tail', False):
            clip, offset = aligned_clip(x[:k], ll[:k], t)
        video = clip[:, :, None].expand(-1, -1, 3, -1, -1)
        if context is not None and hasattr(net.backbone,'xcov'):
            from .camus_transfer_xcov import step
            out = step(net.backbone,video,state[:k] if state is not None else None,context[:k])
        elif t==0 and context is not None:
            from .camus_transfer_xview import first
            out = first(net.backbone, video, context)
        else:
            out = net.backbone.stream_clip(video, state[:k] if state is not None else None)
        state = out['final_state']
        z = out['features']
        if not t:
            start = z[:, 0]
        keep = sum(n > t+16 for n in lengths)
        if keep < k:
            if terminals is not None:
                terminals.append(state[keep:k])
            rows = torch.arange(keep, k, device=x.device)
            index = ll[keep:k]-t-1
            if offset is not None:
                index = index + offset[keep:k]
            ends.append(z[rows, index//2])
        h = out['frame_outputs'].mean(2)
        if offset is not None:
            # Overlap is encoder context only. EF sees exactly one descriptor per actual frame.
            pos = offset[:, None] + torch.arange(16, device=x.device)[None]
            h = h.gather(1, pos.clamp_max(15)[:, :, None].expand(-1,-1,h.shape[-1]))
            h = h.masked_fill((pos >= 16)[:, :, None], 0.)
        chunks.append(F.pad(h, (0, 0, 0, 0, 0, count-k)))
    sequence = torch.cat(chunks, 1)
    if bank is not None:
        bank.append(net.backbone.xcov.summarize(sequence,ll))
    if getattr(net, 'balance_backbone', False) and net.training:
        # Preserve readout values and head gradients; damp only its feedback to the encoder.
        fixed = sequence.detach()
        sequence = fixed + (sequence - fixed) / 6
    pred = read_ef(net.ef, sequence, ll)
    planes = torch.stack((start, torch.cat(ends[::-1])), 1).flatten(0, 1)
    logits = net.seg(planes, x.shape[-1]//8).float()
    # Keep the original frame-level LV boundary residual against the pooled non-LV logit.
    gray = torch.stack((x[:, 0], x[torch.arange(count, device=x.device), ll-1]), 1).flatten(0, 1)
    margin = logits[:, 1] - logits[:, [0, 2, 3]].logsumexp(1)
    refined, _ = net.refiner(gray, margin)
    lv = logits[:, 1] + (refined - margin.clamp(-2, 2))
    coarse = torch.cat((logits[:, :1], lv[:, None], logits[:, 2:]), 1)
    return (pred, coarse, planes) if return_planes else (pred, coarse)


def predict(net, x, lengths, ids, images=None, *, polarity=None):
    """One stream pass for both tasks, including singleton and paired replay."""
    if hasattr(getattr(net,'backbone',None),'xcov'):
        from .camus_transfer_xcov import paired
        pred, coarse, tokens = paired(net,x,lengths,ids,forward)
    elif hasattr(getattr(net,'backbone',None),'xview'):
        from .camus_transfer_xview import paired
        pred, coarse, tokens = paired(net,x,lengths,ids,forward)
    elif polarity is not None or (images is not None and hasattr(net.detail, 'lateral')):
        pred, coarse, tokens = forward(net, x, lengths, return_planes=True)
        if polarity is not None:
            from models.phase_balance import endpoints
            polarity.append(endpoints(net.ef,tokens.mean(1)).reshape(len(ids),2))
    else:
        pred, coarse = forward(net, x, lengths)
        tokens = None
    final = refine(net, images, coarse, ids, x, lengths, tokens) if images is not None else coarse
    return pred, coarse, final


def wall_boundaries(z, y):
    """Balance LV and LV+MYO interfaces in a narrow band on the training target."""
    # Keep a comparable band on the coarse and detail canvases.
    radius = max(1, round(z.shape[-1]/112))
    inner = y == 1
    target = torch.stack((inner, inner | (y == 2)), 1).float()
    def dilate(mask):
        return F.max_pool2d(mask, 2*radius+1, stride=1, padding=radius)
    band = dilate(target) + dilate(-target)
    margin = torch.stack((z[:,1] - torch.logsumexp(z[:,[0,2,3]],1),
                          z[:,1:3].logsumexp(1) - z[:,[0,3]].logsumexp(1)), 1)
    errors = F.binary_cross_entropy_with_logits(margin, target, reduction='none')
    count = band.sum((2,3))
    valid = count > 0
    return ((errors*band).sum((2,3))/count.clamp_min(1)).sum()/valid.sum().clamp_min(1)


def seg_loss(z, y, wall=False):
    if y.ndim == 4:
        if wall or y.shape != z[:, 1:].shape:
            raise ValueError('Expected three occupancy channels and no wall loss')
        # FP16 storage can put the three fractions slightly above one.
        target = y.float().clamp_min(0)
        target = target / target.sum(1, keepdim=True).clamp_min(1)
        background = (1 - target.sum(1, keepdim=True)).clamp_min(0)
        ce = F.cross_entropy(z, torch.cat((background, target), dim=1))
    else:
        target = (y[:, None] == torch.arange(1, 4, device=y.device)[None, :, None, None]).float()
        ce = F.cross_entropy(z, y.long())
    prob = z.softmax(1)[:, 1:]
    dice = (2*(target*prob).sum((2,3)) + 1)/((target+prob).sum((2,3))+1)
    if wall:
        ce = .75*ce + .25*wall_boundaries(z,y)
    return 1-dice.mean() + .3*ce


def losses(net, batch, *, direct_targets=None):
    ids, x, lengths, labels, y, *extra = batch
    polarity = [] if hasattr(getattr(net,'ef',None),'balance') else None
    options = {} if polarity is None else dict(polarity=polarity)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
        pred, coarse, z = predict(net, x, lengths, ids, extra[0] if extra else None,**options)
    if direct_targets is not None and not hasattr(net, 'geometry'):
        raise ValueError('View-local targets need a paired EF objective')
    # ids follow the actual length-sorted packing, not the patient draw order.
    view_labels = labels if direct_targets is None else direct_targets[ids]
    ef = F.smooth_l1_loss(pred, view_labels, beta=2.)
    if hasattr(net, 'geometry'):
        # Undo packing before coupling the two distinct acquisitions of each case.
        order = pair_order(ids)
        mean = pred[order].view(-1,2).mean(1)
        paired = z.view(len(order), 2, 4, *z.shape[-2:])[order].flatten(0,1)
        fused = .5*(mean + paired_shape(net, paired))
        if hasattr(net, 'mono_fit'):
            views = torch.arange(len(order), device=z.device) % 2
            mono = .5*(pred[order] + single_view(paired, net.mono_fit, views))
            ef = .5*ef + .5*F.smooth_l1_loss(mono, labels[order], beta=2.)
        ef = .5*ef + .5*F.smooth_l1_loss(fused, labels[order][::2], beta=2.)
    wall = getattr(net, 'wall', False)
    seg = seg_loss(coarse, y, wall)
    if extra:
        seg = .25*seg + .75*seg_loss(z, extra[-1], wall)
    total = seg + ef/20
    if polarity is not None:
        from models.phase_balance import anchor
        area = (y==1).sum((-1,-2)).reshape(len(ids),2)
        distinct = torch.as_tensor(lengths,device=y.device)>2
        total = total+.04*anchor(polarity[0],area,distinct).mean()
    if getattr(net, 'contraction', False):
        # Both endpoints are adjacent within a view, even after sorting by cine length.
        total = total + (.15/20)*contraction_loss(z, extra[1] if extra else y)
    if hasattr(net, 'contrast_fit'):
        # Use the same 112-pixel TRAIN grid as the two affine fits.
        targets = y.view(len(ids), 2, *y.shape[-2:])[order].flatten(0, 1)
        total = total + (.25/20)*contrast_loss(pred[order].view(-1, 2), targets, net.contrast_fit)
    return torch.stack((total, seg, ef))


def probe(net, data, effective):
    trials = []
    net.train()
    for b in (16, 8, 4, 2, 1):
        if b > effective:
            continue
        ids = data.by_length[:b]
        if hasattr(net, 'geometry'):
            if b < 2:
                continue
            patients = list(dict.fromkeys(i//2 for i in data.by_length))
            ids = [2*p+v for p in patients[:b//2] for v in (0, 1)]
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            for i in range(3):
                net.zero_grad(set_to_none=True)
                if i == 1:
                    torch.cuda.synchronize()
                    start = time.monotonic()
                loss = losses(net, data.batch(ids, True), direct_targets=data.direct_targets)[0]
                loss.backward()
                del loss
            torch.cuda.synchronize()
            elapsed = time.monotonic()-start
            peak = torch.cuda.max_memory_allocated()
            free, _ = torch.cuda.mem_get_info()
            headroom = free + torch.cuda.memory_reserved() - peak
            norms = {}
            for name in ['backbone', 'ef', 'seg', 'refiner'] + (['detail'] if data.detail else []):
                grads = [p.grad.norm() for p in getattr(net,name).parameters() if p.grad is not None]
                norm = float(torch.stack(grads).norm())
                if not 0 < norm < math.inf:
                    raise RuntimeError(f'Bad {name} gradient')
                norms[name] = norm
            if hasattr(net.backbone,'xcov'):
                norm = float(net.backbone.xcov.out.weight.grad.norm())
                if not 0<norm<math.inf:
                    raise RuntimeError('Missing covariance gradient')
                norms['xcov'] = norm
            if hasattr(net.ef,'balance'):
                norm = float(net.ef.balance.polarity.weight.grad.norm())
                if not 0<norm<math.inf:
                    raise RuntimeError('No polarity gradient')
                norms['polarity'] = norm
            trial = dict(micro=b, views_s=2*b/elapsed, gib=peak/2**30,
                         safe=headroom>2*2**30, gradients=norms)
        except torch.cuda.OutOfMemoryError:
            trial = dict(micro=b, safe=False, oom=True)
        finally:
            net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        print('CAMUS probe', trial, flush=True)
        trials.append(trial)
        if sum(t['safe'] for t in trials) >= 3:
            break
    valid = [t for t in trials if t['safe']]
    if not valid:
        raise RuntimeError('No safe microbatch')
    return max(valid, key=lambda t:t['views_s'])['micro'], trials
