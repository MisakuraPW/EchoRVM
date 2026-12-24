"""Counterbalanced, same-target history audit. Uses no labels or held-out inputs."""
import numpy as np
import torch

from models.final_temporal_mae import load_final_model
from models.video_mae import tubelet_patchify
from research_pipeline import ar_visibility as av
from research_pipeline.artifacts import digest, file_hash
from tools.ar_rolling_stats import paired


def target_errors(model, video, masks, gradients=False):
    """Skip the first three reconstructions. They do not feed the state."""
    state = None
    history = []
    for t, x in enumerate(video.split(16, 1)):
        mask = masks[:, t]
        idx = mask.byte().argsort(dim=1, stable=True)[:, :152]
        read = state if t != 3 else state.clone()
        tokens, _ = model.encode_current(x, mask, read, visible_indices=idx)
        if t < 3:
            _, state = model.memory(tokens.mean(1, keepdim=True), state)
            if t == 0 and gradients:
                state = state.detach().requires_grad_(True)
            history.append(state)
    direct = state.clone()
    pred = model._decode(tokens, mask, direct, visible_indices=idx)
    target = tubelet_patchify(model._normalize_input(x), 2, 8)
    if model.norm_pix_loss:
        target = (target - target.mean(-1, keepdim=True)) / (
            target.var(-1, keepdim=True, unbiased=False) + 1e-6).sqrt()
    errors = (pred.float() - target.float()).square().mean(-1)
    if gradients:
        grads = torch.autograd.grad((errors * mask).sum() / mask.sum(), [*history, read, direct])
        norms = [g.norm().item() for g in grads]
        if not np.isfinite(norms).all() or min(norms[:4]) <= 0 or (norms[4] == 0) != model.zero_decoder_history:
            raise ValueError('Unexpected cross-clip gradient paths')
        return dict(zip(('first', 'second', 'third', 'encoder', 'direct_decoder'), norms))
    return errors.view(-1, 8, 196).mean(1), tokens


def summarize(values):
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError('Expected paired losses in 00/01/10/11 order')
    absent = values[:, 0] - values[:, 2]
    present = values[:, 1] - values[:, 3]
    diffs = np.column_stack((absent, present, present - absent, values[:, 0] - values[:, 1]))
    return dict(loss=dict(zip(av.CONDITIONS, values.mean(0).tolist())),
                **dict(zip(('far_without_near', 'far_with_near', 'interaction', 'near_without_far'),
                           paired(diffs, np.zeros_like(diffs))[:, 2:].tolist())))


def audit(path, dataset, direct, smoke, device='cuda'):
    model, _, info = load_final_model(path)
    if info['initialized_keys'] or info['discarded_keys'] or model.visible_spatial_tokens(0) != 19:
        raise ValueError('Expected intact A-R reader')
    model = model.to(device).eval().requires_grad_(False)
    model.zero_decoder_history = not direct
    dataset.set_epoch(440)
    eligible = [i for i, r in enumerate(dataset.dataset.records) if r['frames'] >= 64]
    if any(r['split'] != 'train' for r in dataset.dataset.records):
        raise ValueError('Visibility audit is TRAIN only')
    count = min(len(eligible), 4) if smoke else 384
    selection = np.random.default_rng(24120).choice(eligible, count, replace=False)
    losses, sensitivities, keys = [], [], []
    g = torch.Generator().manual_seed(24121)
    for i in range(0, count, 16):
        batch = [dataset[int(idx)] for idx in selection[i:i + 16]]
        keys.extend((int(s['record_index']), s['frame_indices'].tolist()) for s in batch)
        x = torch.stack([s['video'] for s in batch]).to(device)
        if x.shape[1] != 64:
            raise ValueError('Missing full four-clip observation')
        if model.in_chans != x.shape[2]:
            x = x[:, :, :1].expand(-1, -1, model.in_chans, -1, -1)
        order = torch.rand(len(x), 196, generator=g).argsort(1).to(device)
        views = [av.plan(order, [64] * len(batch), r) for r in range(4)]
        if not i:
            grad = target_errors(model, x[:2], views[0][:2], gradients=True)
        estimates, encoded = [], []
        with torch.no_grad():
            for r, masks in enumerate(views):
                errors, tokens = target_errors(model, x, masks)
                matched = errors.gather(1, order[:, :32]).reshape(len(x), 4, 8).mean(-1)
                estimates.append(matched.roll(-r, 1))
                encoded.append(tokens.float())
            losses.append(torch.stack(estimates).mean(0).cpu().numpy())
            z = torch.stack(encoded)
            spread = z.var(0, unbiased=False).mean((1, 2)) / z.square().mean((0, 2, 3)).clamp_min(1e-8)
            sensitivities.append(spread.sqrt().cpu().numpy())
    result = summarize(np.concatenate(losses))
    result.update(n=count, source=file_hash(path), panel=digest(keys), grad=grad, direct=direct,
                  relative_target_token_rms=float(np.concatenate(sensitivities).mean()))
    print('History audit', path.parent.name, result, flush=True)
    return result
