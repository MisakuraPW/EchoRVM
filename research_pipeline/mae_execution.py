"""Active-clip batching for deterministic, complete-clip SSL windows."""

import torch

from models.final_temporal_mae import FinalTemporalMAE
from models.video_mae import tubelet_patchify


def supported(model):
    # Stochastic layers depend on execution order; keep their reference path.
    return (isinstance(model, FinalTemporalMAE) and model.research_mask in {'tube', 'complementary'}
            and not any(getattr(layer, 'p', 0) or getattr(layer, 'drop_prob', 0)
                        for layer in model.modules()))


def local_objective(model, clip, mask, indices, state, *, return_encoded=False, orbit_context=None):
    paired = getattr(model,'paired_stem',False)
    if paired:
        from models import paired_stem
        paths = paired_stem.encode(model,clip,mask,state,indices)
        encoded = raw = paths.mean(1)
    else:
        opts = {} if orbit_context is None else dict(orbit_context=orbit_context)
        encoded, raw = model.encode_current(clip, mask, state, visible_indices=indices,**opts)
    writing = raw if model.memory_write_source == 'local' else encoded
    if getattr(model, 'dynamics', None):
        pooled = model.write_summary(writing, mask, torch.ones_like(mask), state)
    elif getattr(model, 'trend_slot', False):
        pooled = model.write_summary(writing, mask, None, state)
    elif getattr(model, 'forward_variant', None) == 'mid_temporal_write':
        pooled = model._call(model.temporal_writer, writing, None, None)
    elif (model.memory_mode in {'global', 'none'} and model.memory_compression == 'mean'
            and getattr(model, 'forward_variant', None) not in {'content_write', 'mid_temporal_write'}):
        pooled = writing.mean(1, keepdim=True)
    else:
        pooled = model.write_summary(writing, mask, torch.ones_like(mask), state)
    pred = (paired_stem.decode(model,paths,mask,state,indices) if paired else
            model._decode(encoded, mask, state, visible_indices=indices))
    target = tubelet_patchify(model._normalize_input(clip), model.tubelet_size, model.patch_size)
    if model.norm_pix_loss:
        target = (target-target.mean(-1, keepdim=True))/(target.var(-1, keepdim=True, unbiased=False)+1e-6).sqrt()
    error = ((pred.float()-target.float()).square().mean(-1)*mask).sum(1)
    if model.memory_mode != 'none':
        _, state = model._call(model.memory, pooled, state)
    result = error, mask.float().sum(1), state
    return (*result, encoded) if return_encoded else result


def enable_compiled_clips(model):
    """Compile only tensor work; parameter/state-dict names remain unchanged."""
    if (not supported(model) or model.frame_readout != 'repeat' or model.memory_mode != 'global'
            or model.memory_compression != 'mean' or model.gradient_checkpointing
            or getattr(model, 'forward_variant', None) in {'content_write', 'mid_temporal_write'}):
        raise ValueError('Compiled clips require deterministic B0/A global-repeat execution without recomputation')
    import functools
    model._pipeline_compiled_clip = torch.compile(functools.partial(local_objective, model),
                                                   dynamic=True, fullgraph=True)


def active_clip_loss(model, samples, seed, *, observer=None, mask_plan=None, relations=None):
    """Same per-window objective, but batch real clips across unequal lengths.

    A finished window leaves the active batch. No padding, state detachment,
    prefix truncation, sample reordering or cross-patient state reuse is used.
    """
    if not samples or not supported(model):
        raise ValueError('Active-clip execution requires a deterministic temporal MAE')
    if observer is not None and (getattr(model, '_pipeline_compiled_clip', None) is not None
                                 or getattr(model, 'asymmetric_mask', False)):
        raise ValueError('Feature observation requires eager clips without subgroup splitting')
    if mask_plan is not None and getattr(model, 'asymmetric_mask', False):
        raise ValueError('Cannot combine two visibility schedules')
    device = next(model.parameters()).device
    lengths = [len(sample['video']) for sample in samples]
    if any(t < model.local_frames or t % model.local_frames for t in lengths):
        raise ValueError('SSL windows must contain real complete local clips')
    if any(tuple(s['video'].shape[-2:]) != (model.img_size, model.img_size) for s in samples):
        raise ValueError('MAE data/model spatial contract mismatch')
    # Short records keep their original budget and full training eligibility.
    full = [t == 4*model.local_frames for t in lengths]
    if getattr(model, 'asymmetric_mask', False) and any(full) and not all(full):
        groups = [[s for s, flag in zip(samples, full) if flag == role] for role in (True, False)]
        return sum(active_clip_loss(model, group, seed)*len(group)/len(samples) for group in groups)
    asymmetric = all(full)
    gt, gh, gw = model.token_grid
    orders = []
    for sample in samples:
        generator = torch.Generator(device=device).manual_seed(seed + int(sample['record_index'])*1009)
        orders.append(torch.rand(1, gh*gw, generator=generator, device=device).argsort(-1))
    orders = torch.cat(orders)
    planned = None if mask_plan is None else mask_plan(orders, lengths)
    # Preserve the loader's pinned storage instead of concatenating pageable CPU
    # clips at every recurrent step. Device-side stacking stays asynchronous.
    videos = [sample['video'].to(device, non_blocking=True) for sample in samples]
    state, old_active = None, list(range(len(samples)))
    numerator = torch.zeros(len(samples), device=device)
    denominator = torch.zeros_like(numerator)
    for step in range(max(lengths)//model.local_frames):
        start = step*model.local_frames
        active = [i for i, length in enumerate(lengths) if start < length]
        ids = torch.tensor(active, device=device)
        if state is not None and active != old_active:
            positions = torch.tensor([old_active.index(i) for i in active], device=device)
            state = state.index_select(0, positions)
        clip = torch.stack([videos[i][start:start+model.local_frames] for i in active])
        if model.in_chans == 1:
            clip = clip[:, :, :1]
        elif clip.shape[2] == 1:
            clip = clip.expand(-1, -1, model.in_chans, -1, -1)
        if planned is None:
            mask = model.reconstruction_mask(len(active), device, step, orders.index_select(0, ids),
                                             asymmetric=asymmetric)
        else:
            mask = planned[:, step].index_select(0, ids)
        keep = gt*model.visible_spatial_tokens(step, asymmetric=asymmetric)
        indexed = model.frame_readout == 'repeat'
        indices = mask.to(torch.int8).argsort(dim=1, stable=True)[:, :keep] if indexed else None
        step_function = getattr(model, '_pipeline_compiled_clip', None)
        if hasattr(model,'orbit'):
            if step_function is not None or observer is not None:
                raise ValueError('Orbit uses explicit eager segment indexing')
            trace = [] if relations is not None else None
            error,count,state = local_objective(model,clip,mask,indices,state,orbit_context=(step,None,trace))
            if step and relations is not None:
                relations.append((active,*trace[0]))
        elif observer is not None:
            error, count, state, encoded = local_objective(model, clip, mask, indices, state, return_encoded=True)
            observer(clip, encoded, orders.index_select(0, ids), indices, ids, active)
        else:
            error, count, state = (step_function(clip, mask, indices, state) if step_function is not None else
                                   local_objective(model, clip, mask, indices, state))
        included = torch.tensor([start+model.local_frames > lengths[i]-min(lengths[i], model.reconstruction_recent_frames)
                                 for i in active], device=device)
        numerator = numerator.index_add(0, ids, error*included)
        denominator = denominator.index_add(0, ids, count*included)
        old_active = active
    pixel = (numerator/denominator.clamp_min(1)).mean()
    orth = model.frame_expansion.orthogonal_loss() if model.frame_readout in {'factorized', 'soft_factorized'} else pixel.new_zeros(())
    return pixel + model.dynamic_orthogonal_weight*orth
