"""T12: start the T6 spatial augmentation at C. Only the final package competes against T6."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research_pipeline import ar_t12 as t12
from research_pipeline.artifacts import file_hash,layout,run_lock,verify_done
from tools import run_ar_t6 as recipe, run_ar_t11 as ref
from tools.run_patch8_stage_a import read,lock_selection,verify_inputs

ROOT = recipe.ROOT.with_name('outputs_ar_t12')
OLD = recipe.jo.parent.OLD/'result/ar_joint_20261206/joint_ft'
HASHES = dict(summary='05d23fa9e7c92092dc84d01331259fbc326869a69db0a72c76e09bd9292d36a4',
              request='f8d6c50b26cf676291d1fd39d373a9bc37315be97ea63bea5bbc2384dd0bf42b',
              preflight='105fe59476b55c7940794ba1cc3f9cdfb5bfcad54e0dd7e728b4a4418fea50d6')
COMMON = [f for f in recipe.COMMON if f!='JO2.json']+['ShiftJO.json','C.csv','C.json']
FORMAL = COMMON+['C.png']+[f for f in recipe.FORMAL if f not in recipe.COMMON]


def plan(tag,smoke):
    cfg,p = recipe.plan(tag,smoke)
    control = OLD.parent/'joint_control'
    for name,sha in HASHES.items():
        path = (control if name=='preflight' else OLD)/(name+'.json')
        if file_hash(path)!=sha:
            raise ValueError('Original C recipe mismatch: '+name)
    req = read(OLD/'request.json')
    c = req['config']
    stage = c.pop('stage')
    pre = read(control/'preflight.json')
    if (not pre['train_only_scales'] or pre['scales']!=t12.SCALES or stage['loss_scales']!=t12.SCALES
            or stage!=c['stages'][0] or read(control/'preflight_identity.json')['source']!=t12.SSL
            or file_hash(req['source'])!=t12.SSL or not Path(req['source']).samefile(stage['source'])
            or verify_inputs(OLD)['source']!=t12.SSL or file_hash(ref.BASE/'DONE.json')!=ref.SEAL
            or not verify_done(ref.BASE) or file_hash(ref.CKPT/'T6.pt')!=ref.SOURCE
            or read(ref.BASE/'TEST_LOCK.json')['T6']!=ref.SOURCE):
        raise ValueError('Broken C or T6 lineage')
    c.update(run=dict(root=str(ROOT.with_name('outputs_ar_t12_c')),tag=p['tag']),
             adapter='research_pipeline.ar_t12:build_c',smoke=smoke)
    c['runtime'].update(batch_candidates=[4,8],worker_candidates=[2,4],checkpoint_candidates=[False])
    if smoke:
        c['data'].update(patient_cap=8,pair_draws=4)
        c['training'].update(epochs=1,eval_every=1,patience=None,min_epochs=0,effective_batch=2,tensorboard=False)
        c['runtime'].update(autotune=False,micro_batch=1,batch_candidates=[1,2],worker_candidates=[0])
    cfg['run']['root'] = str(ROOT.with_name('outputs_ar_t12_joint'))
    cfg['adapter'] = 'research_pipeline.ar_t12:build_jo'
    p.pop('JR')
    p.update(source=t12.SSL,T6=ref.SOURCE,seal=ref.SEAL,original_C=HASHES,scales=t12.SCALES,
             rule='Only C adds T6-style post-A4 TRAIN integer shifts, all in-window traces protected. '
                  'Original C VAL loss selection, then T6 JO8 + cycle mean, JOD, JA, JF. No TTA.',
             gate='T6 gate relative to T6; one candidate with joint VAL lock then full TEST.')
    p['code'].extend(file_hash(f) for f in (__file__,t12.__file__,t12.joint.__file__,ref.__file__))
    return recipe.validate(c),recipe.validate(cfg),p


def plot_c(rows,dest,selected):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10,3),tight_layout=True)
    for ax,key,title in zip(fig.subplots(1,3),('train_loss','val_loss','c_fallback'),
                            ('C: normalized train loss','C: VAL selection loss','Protected windows / epoch')):
        valid = [(int(r['epoch']),float(r[key])) for r in rows if r[key]]
        ax.plot(*zip(*valid),'.-',color='#006b70')
        ax.axvline(selected,color='#ad4924',ls=':')
        ax.set(title=title,xlabel='Epoch')
    fig.savefig(dest/'C.png',dpi=140)


def first(c,cfg,p,dest):
    if not verify_done(layout(c,'joint_ft')['result']):
        if shutil.disk_usage(ROOT).free<17*2**30:
            raise OSError('Need 17 GiB before C')
        recipe.execute(c,only=['joint_ft'])
    d,s,path,request = recipe.jo.parent.locked_checkpoint(Path(c['run']['root']),p['tag'],'joint_ft')
    rows = recipe.jm.table(d/'metrics.csv')
    best = int(min((r for r in rows if r['val_loss']),key=lambda r:float(r['val_loss']))['epoch'])
    proto = verify_inputs(d)
    if (proto['source']!=t12.SSL or proto['adapter']!=c['adapter'] or s['smoke']!=p['smoke']
            or proto['training']!=dict(verify_inputs(OLD)['training']) and not p['smoke']
            or request['config']['stage']!=c['stages'][0] or best!=s['selected_epoch']
            or len(rows)!=s['epoch'] or s['synthetic']):
        raise ValueError('C source, budget or selection drift')
    if not p['smoke']:
        t12.verify_c(rows,recipe.jm.table(OLD/'metrics.csv'))
        plot_c(rows,dest,best)
    recipe.csv_rows(dest/'C.csv',rows)
    origin = dict(c_identity=s['protocol_sha256'],c_epoch=best,c_sha=file_hash(path),
                  summary_sha=file_hash(d/'summary.json'))
    lock_selection(dest/'C.json',dict(origin,epochs=len(rows),source=proto['source'],scales=t12.SCALES,
                                      train_s=s['completed_train_seconds'],val_s=s['completed_validation_seconds']))
    stage = cfg['stages'][0]
    stage.update(original_c=stage['source'],source=str(path),parent_result=str(d),**origin)
    return origin


def run(c,cfg,p,dest,ckpt):
    lock_selection(dest/'protocol.json',p)
    parent = first(c,cfg,p,dest)
    exp,initial,origin = recipe.joint(cfg,dict(p,source=parent['c_sha']),dest,ckpt,base='ShiftJO')
    if recipe.je.signature(initial)!=read(ref.BASE/'features.json')['initial_jf']:
        raise ValueError('Different JF initialization')
    ref.finish(cfg,p,exp,initial,origin,dest,ckpt,arm='T12',base='ShiftJO',common=COMMON,formal=FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=recipe.safe_name)
    args = parser.parse_args()
    c,cfg,p = plan(args.tag,args.action=='smoke')
    print(p,flush=True)
    if args.action=='plan':
        return
    dest,ckpt = ROOT/'result'/p['tag'],ROOT/'ckpt'/p['tag']
    ckpt.mkdir(parents=True,exist_ok=True)
    with run_lock(dest):
        if not verify_done(dest):
            run(c,cfg,p,dest,ckpt)
        elif read(dest/'protocol.json')!=p:
            raise ValueError('Different sealed study')
        if not p['smoke']:
            recipe.archive(dest,FORMAL)


if __name__=='__main__':
    main()
