"""A-R variable clips: shared datasets/heads, learner and policy phase adapter."""

import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.variable_clip import (LengthPolicy, credit_loss, fixed_partition, random_partition, rollout)
from . import coverage_repair, echo, spatial_baseline
from .artifacts import digest, file_hash
from .readout_calibration import CalibratedExperiment


def recipe_rng(seed, epoch, sample, stream):
    return np.random.default_rng(int(digest([seed, epoch, sample['sample_id'], stream])[:16], 16))


def real_window(sample, device, channels):
    drop = int(sample.get('left_padding_frames', 0))
    video = sample['video'][drop:].to(device, non_blocking=True)
    index = int(sample.get('target_index', -1))
    target = index-drop if index >= 0 else None
    if sample.get('prefix_frames', 0) or (target is not None and not 0 <= target < len(video)):
        raise ValueError('Expected H0 and a real target inside the window')
    if video.shape[1] == 1 and channels == 3:
        video = video.expand(-1, 3, -1, -1)
    return video[:, :channels], target


def path_stats(paths, frames):
    n = len(paths)
    clips = sum(map(len, paths))
    odd = sum(x % 2 for path in paths for x in path)
    return dict(clips_per_window=clips/n, odd_segment_rate=odd/clips,
                single_segment_rate=sum(len(x) == 1 for x in paths)/n,
                padded_frames_per_window=odd/n, history_reads_per_window=(clips-n)/n,
                groups_per_window=(sum(frames)+odd)/(2*n), real_frames_per_window=sum(frames)/n)


class VariableTask(nn.Module):
    def __init__(self, task_model, cap, actor):
        super().__init__()
        self.backbone, self.head = task_model.backbone, task_model.head
        self.task, self.mode = task_model.task, task_model.mode
        if task_model.append_boundary or task_model.exit_name != 'final' or task_model.linear:
            raise ValueError('Variable clips use the calibrated final-exit FT heads only')
        self.policy = LengthPolicy(self.backbone.embed_dim, cap) if actor else None

    def forward(self, samples, paths, *, generators=None, policy_grad=False, bucket=True):
        device = next(self.head.parameters()).device
        windows = [real_window(s, device, self.backbone.in_chans) for s in samples]
        videos, targets = zip(*windows)
        rows = rollout(self.backbone, videos, paths, policy=self.policy, generators=generators,
                       fps=[float(s.get('fps', 0)) for s in samples], task=self.task,
                       targets=[(t,) for t in targets], bucket=bucket, policy_grad=policy_grad)
        if self.task == 'ef':
            if any(len(r['features']) != 64 for r in rows):
                raise ValueError('EF requires the same complete real W64 in all arms')
            values = self.head(torch.stack([r['features'] for r in rows]), 0)
            ends = [len(r['lengths'])-1 for r in rows]
        else:
            values = self.head(torch.stack([r['target_maps'][t] for r,t in zip(rows, targets)]),
                               self.backbone.token_grid[1])
            ends = [r['target_actions'][t] for r,t in zip(rows, targets)]
        return values, rows, ends


class VariableExperiment(CalibratedExperiment):
    @property
    def backbone(self):
        return self.model if self.task == 'mae' else self.model.backbone

    def train_mode(self):
        self.model.train()
        if self.phase == 'actor':
            self.model.backbone.eval()
            self.model.head.eval()
        if self.phase == 'joint':
            self.model.policy.eval()

    def _paths(self, samples, mode, epoch, explicit=None):
        paths, draws = [], []
        for s in samples:
            n = len(s['video'])-int(s.get('left_padding_frames', 0))
            rng = recipe_rng(self.seed, epoch, s, 'partition')
            route = mode
            if route == 'mix':
                value = rng.random()
                route = 'sample' if value < .5 else 'argmax' if value < .75 else 'random'
            if explicit is not None:
                path = explicit[s['sample_id']]
            elif route == 'random':
                path = random_partition(n, self.cap, rng)
            elif route in {'sample', 'argmax'}:
                path = route
            else:
                path = fixed_partition(n, int(route))
            paths.append(path)
            draws.append(recipe_rng(self.seed, epoch, s, 'policy').integers(0, 2**63-1))
        device = next(self.model.parameters()).device
        generators = [torch.Generator(device=device).manual_seed(int(i)) if p == 'sample' else None
                      for i,p in zip(draws, paths)]
        return paths, generators

    def _lengths(self, samples):
        return [len(s['video'])-int(s.get('left_padding_frames', 0)) for s in samples]

    def _training_epoch(self):
        return int(self.train.dataset.epoch.value)

    def calibration_samples(self, batch_size):
        # Dataset-specific stress windows bypass IdentifiedDataset.__getitem__.
        return [dict(sample, sample_id=f'calibration:{index}')
                for index, sample in enumerate(super().calibration_samples(batch_size))]

    def _mae_results(self, samples, training, force_partition=None):
        device = next(self.model.parameters()).device
        videos = [real_window(s, device, self.model.in_chans)[0] for s in samples]
        epoch = self._training_epoch() if training else 0
        masks = []
        count = self.model.token_grid[1]*self.model.token_grid[2]
        keep = self.model.visible_spatial_tokens(0, asymmetric=False)
        for s in samples:
            seed = self.seed + (epoch*1000003 if training else 9173) + int(s['record_index'])*1009
            gen = torch.Generator(device=device).manual_seed(seed)
            masks.append(torch.rand(count, generator=gen, device=device).argsort()[:keep].sort().values)
        mode = force_partition if force_partition is not None else self.mode if training else 16
        paths, _ = self._paths(samples, mode, epoch)
        return rollout(self.model, videos, paths, visibility=masks)

    def _per_target_loss(self, values, samples):
        if self.task == 'ef':
            return (values*100-torch.stack([s['target'] for s in samples]).to(values)).abs()
        target = torch.stack([s['mask'] for s in samples]).to(device=values.device, dtype=torch.long)
        truth, prob = F.one_hot(target, 2).permute(0, 3, 1, 2).float(), values.float().softmax(1)
        return (1-(2*(prob*truth).sum((2, 3))+1e-5)/(prob.sum((2, 3))+truth.sum((2, 3))+1e-5)).mean(1)

    def actor_loss(self, samples, update_stats=True):
        self.model.backbone.eval()
        self.model.head.eval()
        paths, generators = self._paths(samples, 'sample', self._training_epoch())
        sampled, sr, ends = self.model(samples, paths, generators=generators, policy_grad=True)
        with torch.no_grad():
            greedy, gr, _ = self.model(samples, ['argmax']*len(samples))
            a, b = self._per_target_loss(sampled, samples), self._per_target_loss(greedy, samples)
        scale = math.sqrt(self.rms_sq) if self.rms_sq is not None and self.rms_sq > 0 else 1.
        losses, entropies = [], []
        for i, rec in enumerate(sr):
            value, _ = credit_loss(a[i], b[i], rec['logs'], [ends[i]], scale)
            entropy = torch.stack(rec['entropy']).sum()/sum(rec['lengths'])
            losses.append(value-self.entropy_weight*entropy)
            entropies.append(entropy.detach())
        advantage = a-b
        if update_stats:
            self.pending_advantages.append(advantage.detach().float().square())
        self.last_metrics = dict(sample_loss=a.mean(), greedy_loss=b.mean(), advantage=advantage.mean(),
             advantage_positive=(advantage>0).float().mean(), advantage_negative=(advantage<0).float().mean(),
             entropy_per_frame=torch.stack(entropies).mean(), entropy_coefficient=a.new_tensor(self.entropy_weight),
             sample_change_rate=a.new_tensor(sum(x['lengths']!=y['lengths'] for x,y in zip(sr,gr))/len(sr)))
        for key, val in path_stats([r['lengths'] for r in sr], self._lengths(samples)).items():
            self.last_metrics[key] = a.new_tensor(val)
        return torch.stack(losses).mean(), advantage

    def optimizer_metrics(self):
        if not self.pending_advantages:
            return {}
        square = float(torch.cat(self.pending_advantages).mean())
        self.pending_advantages.clear()
        self.rms_sq = square if self.rms_sq is None else .99*self.rms_sq+.01*square
        p = self.model.policy
        def norm(module):
            return math.sqrt(sum(float(x.grad.detach().float().square().sum()) for x in module.parameters() if x.grad is not None))
        return dict(advantage_rms_ema=math.sqrt(self.rms_sq), actor_grad=norm(p),
                    observer_grad=norm(p.observe), state_projection_grad=norm(p.state), output_grad=norm(p.out))

    def loss(self, samples):
        if self.task == 'mae':
            records = self._mae_results(samples, True)
            loss = torch.stack([r['loss'] for r in records]).mean()
        elif self.phase == 'actor':
            return self.actor_loss(samples)[0]
        else:
            epoch = self._training_epoch()
            mode = self.mode
            if self.phase == 'joint':
                mode = 'argmax' if epoch-self.epoch_offset >= self.extra_epochs-2 else 'mix'
            paths, generators = self._paths(samples, mode, epoch)
            output, records, _ = self.model(samples, paths, generators=generators)
            loss = self._task_loss(output, samples)
        for key, value in path_stats([r['lengths'] for r in records], self._lengths(samples)).items():
            self.last_metrics[key] = loss.new_tensor(value)
        return loss

    def stress_loss(self, samples):
        # A random timed probe can miss the large clip that causes OOM later.
        if self.phase == 'actor' or self.mode == 16:
            return self.loss(samples)
        if self.task == 'mae':
            return torch.stack([r['loss'] for r in self._mae_results(samples,True,self.cap)]).mean()
        paths, _ = self._paths(samples,self.cap,0)
        values, _, _ = self.model(samples,paths)
        return self._task_loss(values,samples)

    def evaluate_paths(self, samples, mode=None, explicit=None, boundaries=False):
        if self.task == 'mae':
            rec = self._mae_results(samples, False)
            return torch.stack([r['loss'] for r in rec]).mean(), [
                dict(patient=s['patient'], loss=float(r['loss'])) for s,r in zip(samples,rec)]
        paths, generators = self._paths(samples, self.eval_mode if mode is None else mode, 0, explicit)
        output, records, _ = self.model(samples, paths, generators=generators)
        rows = self._rows(output, samples, boundaries)
        for row,s,r in zip(rows,samples,records):
            path = r['lengths']
            drop = int(s.get('left_padding_frames', 0))
            row.update(partition_lengths=path, source_frame_ids=s['frame_indices'][drop:].tolist(),
                       num_clips=len(path), num_time_groups=sum((x+1)//2 for x in path),
                       padding_frames=sum(x%2 for x in path), history_reads=r['reads'])
        return self._task_loss(output, samples), rows

    def evaluate_batch(self, samples, boundaries=False):
        return self.evaluate_paths(samples, explicit=getattr(self, 'evaluation_paths', None), boundaries=boundaries)

    def preview(self, samples, directory):
        # The inherited visualization assumes a fixed tubelet grid.
        return None

    def initialize_optimizer(self, optimizer):
        if not self.learner_state_path:
            return
        state = torch.load(self.learner_state_path, map_location='cpu', weights_only=False)
        if state['progress']['epoch'] != self.epoch_offset or (
                self.learner_protocol and state['identity'] != self.learner_protocol):
            raise ValueError('Learner continuation must start from its sealed completed training epoch')
        params = [p for group in optimizer.param_groups for p in group['params']]
        source_groups = state['optimizer']['param_groups']
        if len(source_groups) != 1 or len(source_groups[0]['params']) != len(params):
            raise ValueError('Learner optimizer parameter mapping changed')
        # Keep the newly declared LR schedule; inherit AdamW moments and step counters.
        current = optimizer.state_dict()
        group = current['param_groups'][0]['params']
        if group != source_groups[0]['params']:
            raise ValueError('Learner optimizer parameter ordering changed')
        current['state'] = state['optimizer']['state']
        optimizer.load_state_dict(current)
        self.prior_learner_steps = state['progress']['global_step']

    def training_state(self):
        return dict(rms_sq=self.rms_sq, actor_steps=self.actor_steps, actor_calibrated=self.actor_calibrated,
                    actor_seconds=self.actor_seconds, prior_learner_steps=self.prior_learner_steps,
                    actor_optimizer=self.actor_optimizer.state_dict() if self.actor_optimizer else None)

    def restore_training_state(self, state):
        for key in ('rms_sq','actor_steps','actor_calibrated','actor_seconds','prior_learner_steps'):
            setattr(self, key, state[key])
        if self.actor_optimizer:
            self.actor_optimizer.load_state_dict(state['actor_optimizer'])

    def before_epoch(self, epoch, cfg, selection, beat):
        joint_pass = (epoch in self.joint_actor_epochs if self.joint_actor_epochs is not None else epoch % 4 == 0)
        if self.phase not in {'actor', 'joint'} or (self.phase == 'joint' and not joint_pass):
            return dict(actor_updates=self.actor_steps, actor_seconds_cumulative=self.actor_seconds,
                        initial_learner_updates=self.prior_learner_steps)
        from .runtime import loader
        from .engine import amp_context, make_scaler, update_step

        device = next(self.model.parameters()).device
        actor_epoch = epoch if self.phase == 'actor' else self.warm_actor_epochs+epoch//4
        self.entropy_weight = .01*max(0., 1-actor_epoch/4)
        cfg_actor = dict(cfg, training=dict(cfg['training'], effective_batch=self.actor_batch))
        grouping = dict(selection, micro_batch=min(selection['micro_batch'], self.actor_batch))
        if self.phase == 'joint':
            self.model.backbone.requires_grad_(False)
            self.model.head.requires_grad_(False)
            self.model.policy.requires_grad_(True)
        begin = time.perf_counter()
        self.model.eval()
        reader = loader(self.train, cfg_actor, grouping, self._training_epoch())
        if not self.actor_calibrated:
            seen = 0
            with torch.no_grad(), amp_context(cfg, device):
                for samples in reader:
                    self.actor_loss(samples)
                    seen += len(samples)
                    if seen >= self.actor_batch:
                        break
            self.optimizer_metrics()
            self.actor_calibrated = True
        epoch_metrics, seen = defaultdict(float), 0
        if self.phase == 'joint':
            scaler = make_scaler(cfg, device)
            self.actor_optimizer.zero_grad(set_to_none=True)
            pending = 0
            for samples in reader:
                count = len(samples)
                effective = min(self.actor_batch, len(self.train)-seen+pending)
                with amp_context(cfg, device):
                    loss, _ = self.actor_loss(samples)
                scaler.scale(loss*count/effective).backward()
                for k,v in self.last_metrics.items():
                    epoch_metrics[k] += float(v)*count
                pending += count
                seen += count
                if pending == effective:
                    if not update_step(self.model, self.actor_optimizer, scaler, 1.):
                        raise FloatingPointError('Actor update skipped')
                    for k,v in self.optimizer_metrics().items():
                        epoch_metrics[k] += v*pending
                    self.actor_optimizer.zero_grad(set_to_none=True)
                    self.actor_steps += 1
                    pending = 0
                    beat(phase='policy_training', epoch=actor_epoch+1, completed=seen,
                         total=len(self.train), actor_updates=self.actor_steps)
            if pending or seen != len(self.train):
                raise ValueError('Incomplete policy epoch')
            self.model.backbone.requires_grad_(True)
            self.model.head.requires_grad_(True)
            self.model.policy.requires_grad_(False)
        self.actor_seconds += time.perf_counter()-begin
        return dict(actor_updates=self.actor_steps, actor_seconds_cumulative=self.actor_seconds,
                    initial_learner_updates=self.prior_learner_steps,
                    **{f'actor_{k}':v/max(1, seen) for k,v in epoch_metrics.items()})


def evaluation_dataset(cfg, manifest, split, task):
    data = cfg['data']
    if task == 'seg':
        return coverage_repair.evaluation_dataset(cfg, manifest, split, task)
    from utils.final_temporal_data import WindowDataset
    return WindowDataset(manifest, split, task='ef', allow_test=split == 'test',
                         recent_frames=64, local_frames=16, max_prefix=0, prefix=0, seed=data.get('seed',42))


def supplemental_evaluation_dataset(cfg, manifest, split, task, primary):
    if task != 'ef':
        return None
    from tools.run_ar_ef_pairing import dataset, uniform_starts
    records = [dict(patient=r['patient'], recent_start=start, H=0) for r in primary.records
               for start in uniform_starts(primary.cases[r['patient']]['frames'])]
    return dataset(manifest, split, cfg['data'].get('seed',42), records=records)


def build(cfg, stage, source, device):
    from utils.final_temporal_data import _load_manifest

    kind = stage['kind']
    factory = coverage_repair.build if kind == 'seg' else spatial_baseline.build
    reference = factory(cfg, stage, source, device)
    model = reference.backbone
    if (model.local_frames, model.tubelet_size, model.memory_slots, model.frame_readout,
            model.forward_variant, model.read_after_block, model.research_mask) != (16, 2, 1, 'repeat', 'mid_read', 6, 'tube'):
        raise ValueError('The variable experiment requires an unmodified A-R source')
    if model.asymmetric_mask or model.reconstruction_recent_frames != 64 or cfg['data'].get('max_prefix',0):
        raise ValueError('Only symmetric full-window reconstruction and H0 are allowed')
    model.variable_flat_position = reference.native_config.get('position_embedding') == 'flat_sinusoid'
    cap, phase = stage['length_cap'], stage.get('phase', 'learner')
    task_model = reference.model if kind == 'mae' else VariableTask(
        reference.model, cap, phase in {'actor','joint'}).to(device)
    if kind == 'seg':
        val = evaluation_dataset(cfg, _load_manifest(cfg['data']['coverage_manifest']), 'val', 'seg')
        if cfg['data'].get('limit_val') is not None:
            val.records = val.records[:cfg['data']['limit_val']]
        reference.val = echo.IdentifiedDataset(val, 'val')
        reference.metadata.update(val_ids=sorted({r['patient'] for r in val.records}),
                                  val_records_sha256=digest(val.records))
        reference.metadata['coverage']['validation'] = 'full predefined annotated VAL including causal boundary windows'
        if phase == 'learner':
            from models.final_temporal_mae import load_final_model
            from .readout_calibration import transfer_seg_decoder
            common = stage['common_ssl']
            initial, _, _ = load_final_model(common, seed=reference.seed)
            reference.metadata['head_transfer'] = transfer_seg_decoder(initial, task_model.head)
            reference.metadata['data_files'][common] = file_hash(common)
    data = dict(reference.metadata, partition_mode=stage['partition'], inference_mode=stage['eval_partition'],
                phase=phase, length_cap=cap, length_support=list(range(1,cap+1)), recent_capacity_real_frames=64,
                temporal_padding='copy last pixel frame once for embedding only; no invalid attention rows',
                split_protocol='TRAIN task labels; VAL checkpoint selection; default TEST only after all locks',
                position='original analytic local coordinate; readout restores window frame positions',
                seeds=dict(model=reference.seed,data=cfg['data']['seed'],mask=reference.seed,
                           partition=reference.seed,policy=reference.seed, streams='keyed separately'))
    exp = VariableExperiment(task_model, reference.train, reference.val, kind, data, True, False)
    exp.native_config, exp.pretraining_protocol, exp.seed = reference.native_config, reference.pretraining_protocol, reference.seed
    exp.cap, exp.phase, exp.mode, exp.eval_mode = cap, phase, stage['partition'], stage['eval_partition']
    exp.extra_epochs, exp.epoch_offset = cfg['training']['epochs'], stage.get('epoch_offset',0)
    exp.joint_actor_epochs = stage.get('joint_actor_epochs')
    exp.warm_actor_epochs, exp.actor_batch = stage.get('warm_actor_epochs',2), stage.get('actor_batch',16)
    exp.rms_sq, exp.entropy_weight, exp.pending_advantages = None, .01, []
    exp.actor_steps, exp.actor_seconds, exp.actor_calibrated, exp.prior_learner_steps = 0, 0., False, 0
    exp.actor_optimizer, exp.learner_state_path, exp.learner_protocol = None, None, None
    if kind != 'mae' and phase in {'actor','joint'}:
        payload = torch.load(source, map_location='cpu', weights_only=False)
        missing, unexpected = task_model.load_state_dict(payload['model'], strict=False)
        expected = {f'policy.{k}' for k in task_model.policy.state_dict()} if phase == 'actor' else set()
        if set(missing) != expected or unexpected:
            raise ValueError(f'Unexpected continuation tensor mismatch: {missing}, {unexpected}')
        if phase == 'actor':
            task_model.backbone.requires_grad_(False)
            task_model.head.requires_grad_(False)
        else:
            exp.actor_optimizer = torch.optim.AdamW(task_model.policy.parameters(), lr=1e-4, weight_decay=1e-4)
            # Carry the actor's optimizer state from its final warm-up checkpoint, not a VAL-selected epoch.
            actor_last = Path(source).with_name('last.pt')
            warm = torch.load(actor_last, map_location='cpu', weights_only=False)
            if warm['progress']['epoch'] != exp.warm_actor_epochs or warm['identity'] != payload['identity']:
                raise ValueError('Actor optimizer does not belong to this warm-up checkpoint')
            exp.actor_optimizer.load_state_dict(warm['optimizer'])
            exp.rms_sq = warm['adapter_state']['rms_sq']
            exp.actor_calibrated = warm['adapter_state']['actor_calibrated']
            exp.actor_steps = warm['progress']['global_step']
            task_model.policy.requires_grad_(False)
            exp.metadata['data_files'][str(actor_last)] = file_hash(actor_last)
    if phase in {'joint','continue'} and not stage.get('fresh_learner_optimizer'):
        if phase == 'continue':
            task_model.load_state_dict(torch.load(source,map_location='cpu',weights_only=False)['model'],strict=True)
        path = (Path(stage['learner_state']) if 'learner_state' in stage else
                Path(cfg['run']['root'])/'ckpt'/cfg['run']['tag']/stage['learner_parent']/'last.pt')
        state_hash = file_hash(path)
        if stage.get('learner_state_sha256',state_hash) != state_hash:
            raise ValueError('The sealed M resume checkpoint has changed')
        exp.learner_state_path = path
        exp.learner_protocol = stage.get('learner_protocol')
        exp.metadata['data_files'][str(path)] = state_hash
    return exp
