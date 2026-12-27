"""Fixed A-R400 continuation. EC blocks only the shortcut into the decoder."""
from . import echo
from .artifacts import file_hash

SOURCE = 'b2a06c2f7f8f61b58089053906aebecb4525c1f71309969c2fe3ce85cacfcecb'


def build(config,stage,source,device):
    if stage['id'] not in ('E0','EC','EM','ES2','EFOV','U5SSL','OrbitSSL') or file_hash(source)!=SOURCE or not config['data']['ssl_train_only']:
        raise ValueError('Expected TRAIN-only continuation from A-R400')
    exp = echo.build(config,stage,source,device)
    m = exp.model
    if (m.anchor_tube,m.trend_slot)!=(stage['id']=='EM',stage['id']=='ES2'):
        raise ValueError('Unexpected mask/state intervention')
    info = exp.metadata['initialization']
    if (info['source_epoch']!=400 or info['initialized_keys'] or info['discarded_keys'] or
            (m.forward_variant,m.read_after_block,m.local_frames,m.frame_readout,m.research_mask,
             m.patch_size,m.tubelet_size,m.reconstruction_recent_frames)!=('mid_read',6,16,'repeat','tube',8,2,64)):
        raise ValueError('Not exact A-R400')
    if any(c['split']!='train' for ds in (exp.train,exp.val) for c in ds.dataset.records):
        raise ValueError('Continuation or reconstruction diagnostic outside TRAIN')
    if not config.get('smoke') and len(exp.train)!=7465:
        raise ValueError('TRAIN mismatch')
    exp.epoch_offset = 400
    m.zero_decoder_history = stage['id']=='EC'
    exp.pretraining_protocol.update(source=SOURCE,decoder_context='project_then_zero' if m.zero_decoder_history else 'original',
                                    data_epoch_offset=400)
    if stage['id']=='OrbitSSL':
        from .ar_orbit import attach
        attach(exp,stage,device)
    if stage['id']=='U5SSL':
        m.paired_stem = True
        exp.native_config = dict(exp.native_config,paired_stem=True)
        exp.metadata['native_config'] = exp.native_config
        exp.pretraining_protocol.update(paired_stem=True)
    if stage['id']=='EFOV':
        from .ar_efov import attach
        attach(m, stage['template_fov'])
        exp.pretraining_protocol['template_fov'] = stage['template_fov']
    exp.metadata.update(continuation=exp.pretraining_protocol,
                        evaluation_scope='TRAIN reconstruction only; A-R400 parent exposed to all splits without labels')
    return exp
