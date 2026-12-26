"""Joint motion memory on the same patients, temporal origins and pixel shifts as T6."""
from . import ar_t6
from models.lag_readout import LagReadout


def extra(model):
    if hasattr(model, 'pair_detail'):
        return list(model.pair_detail.parameters())
    if getattr(model.backbone, 'anatomy', None) is not None:
        return list(model.backbone.anatomy.parameters())
    if isinstance(model.ef, LagReadout):
        return list(model.ef.lag.parameters())
    return motion_parameters(model.backbone)


def motion_parameters(backbone):
    if getattr(backbone, 'dynamics', None) in ('assoc','regional','weighted'):
        return list(backbone.motion_writer.parameters())
    if getattr(backbone, 'task_contrast', None) is not None:
        return [p for p in backbone.task_contrast.parameters() if p.requires_grad]
    reader = backbone.feature_fusion
    return [p for layer in (backbone.motion_writer, reader.query, reader.output)
            for p in layer.parameters() if p.requires_grad]


class MotionTraining(ar_t6.ShiftStream):
    def optimizer_groups(self):
        motion = extra(self.model)
        new_ids = {id(p) for p in motion}
        groups = super().optimizer_groups()
        for group in groups:
            group['params'] = [p for p in group['params'] if id(p) not in new_ids]
        groups.append(dict(params=motion, lr=1e-4))
        active = [id(p) for group in groups for p in group['params']]
        expected = {id(p) for p in self.model.parameters() if p.requires_grad}
        if len(active) != len(expected) or set(active) != expected or any(not g['params'] for g in groups):
            raise ValueError('Incomplete or overlapping motion optimizer')
        return groups

    def loss(self, samples):
        if self.model.backbone.dynamics!='weighted':
            return super().loss(samples)
        writer = self.model.backbone.motion_writer
        with writer.capture() as rows:
            main = super().loss(samples)
        scores,_ = writer.scores(rows)
        return main + .05*scores[:,0].mean()

    def before_epoch(self, epoch, cfg, selection, beat):
        audit = super().before_epoch(epoch, cfg, selection, beat)
        audit.update(motion_lr=1e-4)
        return audit


def build(cfg, stage, source, device):
    base = ar_t6.build(cfg, stage, source, device)
    mode = stage['dynamics']
    if mode == 'detail':
        from .ar_p3 import attach
        attach(base.model)
        base.model.to(device)
    elif mode == 'anatomy':
        from models.anatomy_reader import attach
        attach(base.model.backbone)
    elif mode == 'lag':
        base.model.ef = LagReadout.upgrade(base.model.ef)
    elif mode == 'contrast':
        base.model.backbone.enable_task_contrast()
    else:
        base.model.backbone.enable_dynamics(mode)
    if mode == 'trajectory':
        writer = base.model.backbone.motion_writer
        axis = cfg['model']['trajectory_axis']
        writer.axis.copy_(writer.axis.new_tensor(axis['weight']))
        writer.bias.fill_(axis['bias'])
    exp = MotionTraining(base.model, base.train, base.val, base.task, base.metadata, True, False)
    option = dict(task_contrast=True) if mode == 'contrast' else dict(dynamics=mode)
    if mode == 'anatomy':
        option = dict(anatomy=True)
    exp.native_config = dict(base.native_config, **({} if mode in ('lag','detail') else option))
    exp.metadata['motion'] = dict(mode=mode, read_after_block=12 if mode in ('contrast','lag','anatomy','detail') else 6, new_lr=1e-4,
        extra_parameters=sum(p.numel() for p in extra(exp.model)))
    return exp
