"""HJoint: a single T6-budget joint refit with differentiable retired evidence."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_hjoint as hj, ar_je, ar_joint_stream as js
from research_pipeline.artifacts import file_hash,run_lock,verify_done
from tools import run_ar_t6 as recipe, run_ar_t11 as ref
from tools.run_ar_dynamics import check_exposure
from tools.run_patch8_stage_a import lock_selection,read

ROOT = recipe.ROOT.with_name('outputs_ar_hjoint')
COMMON = recipe.COMMON + ['reader.json']
FORMAL = recipe.FORMAL + ['reader.json']


def plan(tag,smoke):
    cfg,p = recipe.plan(tag,smoke)
    if (not verify_done(ref.BASE) or file_hash(ref.BASE/'DONE.json')!=ref.SEAL
            or file_hash(ref.CKPT/'T6.pt')!=ref.SOURCE or read(ref.BASE/'TEST_LOCK.json')['T6']!=ref.SOURCE
            or p['source']!=js.OLD):
        raise ValueError('Wrong T6 or C12 reference')
    cfg['run']['root'] = str(ROOT.with_name('outputs_ar_hjoint_joint'))
    cfg['adapter'] = 'research_pipeline.ar_hjoint:build'
    p.pop('JR')
    p.update(arm='HJoint',T6=ref.SOURCE,seal=ref.SEAL,reference='T6',
             rule='C12 to T6 JO8. Full retired mass in EF TRAIN only, first report unchanged; '
                  'same 128 cap, C0 VAL selection, cycle mean, JOD/JA/JF and full stream deployment.')
    p['code'].extend(file_hash(f) for f in (__file__,hj.__file__,hj.ar_jalign.__file__,js.__file__,
                                          ar_je.__file__,recipe.__file__,ref.__file__))
    return recipe.validate(cfg),p


def verify_reader(head,x):
    # Independent leaves rule out gradients returning through the encoder's recurrent state.
    clips = [c.detach().float().requires_grad_() for c in x.split(16,1)]
    reader = hj.Reader()
    online = ar_je.Online(head,'all')
    errors = []
    for j,c in enumerate(clips):
        online_y = online.push(c.detach())
        if j<3:
            continue
        recent = torch.cat(clips[j-3:j+1],1)
        y = reader(head,recent,[0])
        if j==3:
            torch.testing.assert_close(y,head(recent,0)*100,atol=0,rtol=0)
        torch.testing.assert_close(y,online_y,atol=1e-4,rtol=0)
        errors.append(float((y-online_y).detach().abs().max()))
    grad = torch.autograd.grad(y.sum(),clips[0])[0].norm()
    if len(errors)!=5 or not torch.isfinite(grad) or grad<=0:
        raise ValueError('No retired path to read five')
    return dict(reads=len(errors),first_exact=True,max_abs_pp=max(errors),retired_grad=float(grad))


def run(cfg,p,dest,ckpt):
    lock_selection(dest/'protocol.json',p)
    exp,initial,origin = recipe.joint(cfg,p,dest,ckpt,check_exposure=check_exposure)
    if recipe.je.signature(initial)!=read(ref.BASE/'features.json')['initial_jf']:
        raise ValueError('Changed JF initialization')
    if not (dest/'reader.json').exists():
        train = recipe.jf._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])['train']
        case = next(r for r in train if r['frames']>=128)
        frames = recipe.jm.frames(case,0,128)[None].cuda()
        state,parts = None,[]
        with torch.no_grad():
            for clip in frames.split(16,1):
                out = exp.model.backbone.stream_clip(clip,state)
                state = out['final_state']
                parts.append(out['frame_outputs'].mean(2))
        lock_selection(dest/'reader.json',verify_reader(exp.model.ef,torch.cat(parts,1)))
    ref.finish(cfg,p,exp,initial,origin,dest,ckpt,arm='HJoint',base='JO2',common=COMMON,formal=FORMAL)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=recipe.safe_name)
    args = parser.parse_args()
    cfg,p = plan(args.tag,args.action=='smoke')
    print(p,flush=True)
    if args.action!='plan':
        dest,ckpt = ROOT/'result'/p['tag'],ROOT/'ckpt'/p['tag']
        ckpt.mkdir(parents=True,exist_ok=True)
        with run_lock(dest):
            if not verify_done(dest):
                run(cfg,p,dest,ckpt)
            elif read(dest/'protocol.json')!=p:
                raise ValueError('Sealed protocol changed')
            if not p['smoke']:
                recipe.archive(dest,FORMAL)
