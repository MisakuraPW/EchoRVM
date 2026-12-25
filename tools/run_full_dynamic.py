"""Independent Dynamic replication: archived initialization only, fresh SSL -> C -> T6."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import layout,verify_done,file_hash,run_lock
from tools import run_ar_t12 as template, run_ar_t6 as t6, run_ar_t11 as ref
from tools.run_patch8_stage_a import lock_selection,read,smoke_config

FS = Path('/root/autodl-fs')
STAGE = FS/'outputs_cr_stage_a'
AR = 'patch8_stage_a_v1_AR/pretrain'
ZERO = STAGE/'ckpt'/AR/'epoch_0000.pt'
SHA = '5dc39c385a71dc9f4a6100bf4cd1a781e194da220f1e6a104016c5b6910e65c7'


def ssl_plan(root,tag,smoke):
    if file_hash(ZERO)!=SHA:
        raise ValueError('Unverified initialization')
    cfg = read(STAGE/'result'/AR/'request.json')['config']
    stage = cfg.pop('stage')
    stage['source'] = str(ZERO)
    cfg['stages'] = [stage]
    cfg['stage_a_baseline']['epoch0'] = SHA
    cfg['run'] = dict(root=str(root/'ssl'),tag=tag)
    cfg['runtime'].update(batch_candidates=[16,32],checkpoint_candidates=[False],
                          worker_candidates=[2,4,8],thread_candidates=[2],evict_completed_feature_caches=False)
    cfg['training']['tensorboard'] = False
    return smoke_config(cfg) if smoke else t6.validate(cfg)


def fit(cfg,stage):
    paths = layout(cfg,stage)
    if not verify_done(paths['result']):
        t6.execute(cfg,only=[stage])
    if not verify_done(paths['result']):
        raise ValueError('Incomplete '+stage)
    return paths,read(paths['result']/'summary.json')


def run(root,smoke):
    tag = 'fresh_dynamic'+('_smoke' if smoke else '')
    ssl = ssl_plan(root,tag,smoke)
    c,jo,p = template.plan('fresh_dynamic',smoke)
    c['run'] = dict(root=str(root/'C'),tag=tag)
    c['adapter'] = 'research_pipeline.ar_joint:build'
    jo['run'] = dict(root=str(root/'JO'),tag=tag)
    p.update(tag=tag,arm='Fresh',source_zero=SHA,rule='Independent A-R400 then original C and T6 spatial JO; no T12 C shifts.')
    dest,ckpt = root/'result'/tag,root/'ckpt'/tag
    ckpt.mkdir(parents=True,exist_ok=True)
    with run_lock(dest):
        if verify_done(dest):
            return
        paths,s = fit(ssl,'pretrain')
        path = paths['ckpt']/'final.pt'
        if s['epoch']!=(1 if smoke else 400) or file_hash(path)!=s['checkpoints']['final.pt']['sha256']:
            raise ValueError('Incorrect fresh SSL')
        p['source'] = file_hash(path)
        c['stages'][0]['source'] = str(path)
        lock_selection(dest/'protocol.json',p)
        paths,s = fit(c,'joint_ft')
        d,s,best,_ = t6.jo.parent.locked_checkpoint(Path(c['run']['root']),tag,'joint_ft')
        if s['smoke']!=smoke or s['synthetic'] or file_hash(best)!=s['checkpoints'][best.name]['sha256']:
            raise ValueError('C not locked')
        t6.csv_rows(dest/'C.csv',t6.jm.table(d/'metrics.csv'))
        lock_selection(dest/'C.json',dict(source=p['source'],epoch=s['selected_epoch'],sha=file_hash(best)))
        st = jo['stages'][0]
        # The old template instantiates the module shapes only. build_jo strictly
        # replaces every parameter and buffer with this run's new VAL-selected C.
        st.update(original_c=st['source'],source=str(best),parent_result=str(d),
                  c_identity=s['protocol_sha256'],c_epoch=s['selected_epoch'],
                  c_sha=file_hash(best),summary_sha=file_hash(d/'summary.json'))
        exp,initial,origin = t6.joint(jo,dict(p,source=st['c_sha']),dest,ckpt)
        extras = ['C.json','C.csv']
        ref.finish(jo,p,exp,initial,origin,dest,ckpt,arm='Fresh',base='JO2',
                   common=t6.COMMON+extras,formal=t6.FORMAL+extras)
        if not smoke:
            t6.archive(dest,t6.FORMAL+extras)


if __name__=='__main__':
    if sys.argv[2] not in ('smoke','run'):
        raise SystemExit('Expected smoke or run')
    run(Path(sys.argv[1]),sys.argv[2]=='smoke')
