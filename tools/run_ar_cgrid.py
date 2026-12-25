"""CGrid: single-stream T6 deployment, paired spatial supervision in JO only."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from research_pipeline import ar_cgrid as grid
from research_pipeline.artifacts import file_hash,run_lock,verify_done
from tools import run_ar_hjoint as parent
from tools.run_ar_dynamics import check_exposure
from tools.run_patch8_stage_a import lock_selection,read

recipe,ref = parent.recipe,parent.ref
ROOT = recipe.ROOT.with_name('outputs_ar_cgrid')
EXTRA = ['panel_before.json','panel_after.json']
FORMAL = recipe.FORMAL + EXTRA


def plan(tag,smoke):
    cfg,p = parent.plan(tag,smoke)
    cfg['run']['root'] = str(ROOT.with_name('outputs_ar_cgrid_joint'))
    cfg['adapter'] = 'research_pipeline.ar_cgrid:build'
    p.update(arm='CGrid',rule='Matched T6, extra stop-gradient view before spatial translation for '
             'each shifted TRAIN case. Delta=0 contributes zero. EF Huber beta 1, normalized mask '
             'disagreement on common field only. C12 seed42 epoch0 up to 64 cases; require '
             'EF gap >=.1 pp or aligned hard mask disagreement >=.5 pp, scale by block7 gradient RMS.')
    p['code'].extend(file_hash(f) for f in (__file__,grid.__file__,parent.__file__))
    return recipe.validate(cfg),p


def run(cfg,p,dest,ckpt):
    lock_selection(dest/'protocol.json',p)
    before = dest/'panel_before.json'
    if not before.exists():
        exp = recipe.jo.parent.experiment(cfg)
        lock_selection(before,grid.panel(exp,before=True))
        del exp
        torch.cuda.empty_cache()
    report = read(before)
    print('Fixed C12 TRAIN panel',report,flush=True)
    if not p['smoke'] and (report['cases']!=64 or not report['gate']):
        print('CGrid skipped: insufficient TRAIN signal or coverage',flush=True)
        return
    cfg['stages'][0]['grid_weights'] = report['weights']
    exp,initial,origin = recipe.joint(cfg,p,dest,ckpt,check_exposure=check_exposure)
    if recipe.je.signature(initial)!=read(ref.BASE/'features.json')['initial_jf']:
        raise ValueError('Changed JF initialization')
    after = dest/'panel_after.json'
    if not after.exists():
        result = grid.panel(exp,before=False)
        if any(report[k]!=result[k] for k in ('cases','ef_cases','seg_cases')):
            raise ValueError('Changed TRAIN cohort')
        lock_selection(after,result)
    ref.finish(cfg,p,exp,initial,origin,dest,ckpt,arm='CGrid',base='JO2',
               common=recipe.COMMON+EXTRA,formal=FORMAL)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=recipe.safe_name)
    args = parser.parse_args()
    cfg,p = plan(args.tag,args.action=='smoke')
    print(p['source'],p['arm'],p['gate'],flush=True)
    if args.action!='plan':
        dest,ckpt = ROOT/'result'/p['tag'],ROOT/'ckpt'/p['tag']
        ckpt.mkdir(parents=True,exist_ok=True)
        with run_lock(dest):
            if not verify_done(dest):
                run(cfg,p,dest,ckpt)
            elif read(dest/'protocol.json')!=p:
                raise ValueError('Sealed protocol changed')
            if not p['smoke'] and verify_done(dest):
                recipe.archive(dest,FORMAL)
