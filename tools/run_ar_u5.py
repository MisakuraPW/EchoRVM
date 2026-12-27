"""U5: AR400 continuation and paired-frame full joint transfer, without a probe gate."""
import argparse
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from models import paired_stem
from research_pipeline.artifacts import file_hash,verify_done,run_lock,mark_done
from research_pipeline.config import safe_name,validate
from tools import run_ar_p3 as p3, run_ar_ec as ec, run_ar_extension as extension
from tools.run_patch8_stage_a import read,lock_selection


def run(tag,action,arm='U5'):
    smoke = action=='smoke'
    orbit = arm=='AOrbit'
    stage = 'OrbitSSL' if orbit else 'U5SSL'
    flag = 'orbit' if orbit else 'paired_stem'
    ssl = ec.plan(tag,smoke)
    ssl['stages'] = [dict(id=stage,kind='mae',source=str(ec.SOURCE))]
    if not smoke:
        ssl['runtime'].update(batch_candidates=[8,16,32],checkpoint_candidates=[False],
                              thread_candidates=[2],probe_updates=4,probe_warmup_updates=1)
    ssl = validate(ssl)
    ft = p3.plan(tag,smoke,arm)
    name = ssl['run']['tag']
    root = ec.ROOT/'result'/name/stage
    control = ec.ROOT/'result/ar_ec_20261220'/'E0'
    if not verify_done(control):
        raise ValueError('Unsealed E0')
    ref = read(control/'request.json')['config']
    if not smoke and any(ssl[k]!=ref[k] for k in ('data','training','model')):
        raise ValueError('E0 exposure mismatch')
    if action=='plan':
        print(name,ssl['training'],ft['training'])
        return
    if orbit:
        from research_pipeline import ar_orbit
        cal = ec.ROOT/'result'/(tag+'_orbit_scale.json')
        if not cal.exists():
            if not smoke:
                raise ValueError('Run TRAIN calibration in smoke first')
            full = ec.plan(tag,False)
            full['stages'] = ssl['stages']
            lock_selection(cal,ar_orbit.calibrate(extension.experiment(full)))
            torch.cuda.empty_cache()
        ssl['stages'][0]['calibration'] = read(cal)
    if not verify_done(root):
        if smoke:
            extension.smoke_audit(ssl)
            torch.cuda.empty_cache()
        ec.execute(ssl)
    ec.verify(ssl)
    exposure = extension.check_exposure(root,control,False) if not smoke else dict(smoke=True)
    source = extension.source(name,stage)
    obj = torch.load(source,map_location='cpu',weights_only=False)
    protocol = obj['config']['pretraining_data_protocol']
    if not (protocol[flag] and obj['config']['model'][flag]
            and protocol['source']==ec.ar_ec.SOURCE and obj['epoch']==ssl['training']['epochs']):
        raise ValueError('Invalid pretraining export')
    if orbit:
        assert protocol['calibration']==read(cal)
        assert any(k.startswith('orbit.') for k in obj['model_state_dict'])
    del obj
    sha = file_hash(source)
    ft['stages'][0].update(source=str(source),continuation_sha=sha,parent=ec.ar_ec.SOURCE)
    ft = validate(ft)
    p3.run(ft,smoke)
    evaluated = Path(ft['run']['root'])/'result'/(name+'_evaluation')
    if not verify_done(evaluated) or read(evaluated/'protocol.json')['source']!=sha:
        raise ValueError('Unverified joint result or source')
    if smoke:
        return
    dest = evaluated.parent/(name+'_full')
    with run_lock(dest):
        if not verify_done(dest):
            code = dict(orbit_code=file_hash(ar_orbit.__file__)) if orbit else dict(paired_code=file_hash(paired_stem.__file__))
            lock_selection(dest/'exposure.json',dict(parent=ec.ar_ec.SOURCE,ssl=sha,**code,matched_E0=exposure,
                interpretation='TRAIN-only continuation after all-split unlabeled parent; not a pure architecture effect'))
            files = ['exposure.json']
            if orbit:
                lock_selection(dest/'calibration.json',read(cal))
                files.append('calibration.json')
            for k in read(evaluated/'DONE.json'):
                shutil.copyfile(evaluated/k,dest/k)
                files.append(k)
            for k in ('metrics.csv','summary.json','runtime.json'):
                shutil.copyfile(root/k,dest/('ssl_'+k))
                files.append('ssl_'+k)
            mark_done(dest,files)
        p3.ref.recipe.archive(dest,list(read(dest/'DONE.json')))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=safe_name)
    parser.add_argument('--arm',choices=['U5','AOrbit'],default='U5')
    args = parser.parse_args()
    run(args.tag,args.action,args.arm)
