"""EP: single TRAIN-calibrated auxiliary objective; no change at deployment."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from research_pipeline import ar_ep as ep,ar_ec
from research_pipeline.artifacts import digest,file_hash,layout,write_json
from research_pipeline.config import stage_config,validate
from research_pipeline.mae_execution import active_clip_loss
from tools import run_ar_ec as ec,run_ar_ec_probes as probes
from tools.run_ar_extension import check_exposure,source
from tools.report_ar_ec import read,rows
from utils.checkpoint import atomic_torch_save


def plan(tag,smoke):
    cfg = ec.plan(tag,smoke)
    cfg['adapter'] = 'research_pipeline.ar_ep:build'
    cfg['stages'] = [dict(id='EP',kind='mae',source=str(ec.SOURCE))]
    if not smoke:
        cfg['runtime'].update(batch_candidates=[16,32],thread_candidates=[2,4],
                              checkpoint_candidates=[False],probe_warmup_updates=1,probe_updates=4)
    return validate(cfg)


def panel(exp):
    exp.train.set_epoch(400)
    indices = [i for i,r in enumerate(exp.train.dataset.records) if r['frames']>=64][:8]
    if not indices:
        raise ValueError('No genuine 4-clip calibration cases')
    return [exp.train[i] for i in indices]


def build(cfg):
    stage = cfg['stages'][0]
    exp = ep.build(stage_config(cfg,stage),stage,ec.SOURCE,'cuda')
    exp.model.cuda()
    exp.teacher.cuda()
    return exp


def measure(p,y,rms,constant):
    out = []
    for a,b in zip(p.chunk(3),y.chunk(3)):
        unit = b/rms
        out.append(dict(pairs=len(b),mse=float((a-unit).square().mean()),
                        zero=float(unit.square().mean()),constant=float((unit-constant).square().mean())))
    return out


def calibrate(cfg):
    cfg['model']['ep_calibration'] = dict(source=ar_ec.SOURCE,weight=1.,rms=1.)
    exp = build(cfg)
    samples = panel(exp)
    seed = exp.seed+400*1000003
    model = exp.model.eval()
    trace = []
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pixel,p,y = ep.trajectory(model,exp.teacher,samples,seed,trace)
    rms = y.square().mean().sqrt()
    if not torch.isfinite(rms) or not rms>1e-8:
        raise ValueError('Degenerate motion target')
    unit = y/rms
    aux = (p-unit).square().mean()
    params = [param for param in model.memory.parameters() if param.requires_grad]
    def norm(loss):
        grads = torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        return sum(g.float().square().sum() for g in grads if g is not None).sqrt()
    a,b = norm(pixel),norm(aux)
    history,head = torch.autograd.grad(p[-len(samples):].square().mean(),(trace[0][0],model.ep_head.weight))
    checks = torch.stack([a,b,history.float().norm(),head.norm()])
    if not (torch.isfinite(checks)&(checks>0)).all():
        raise ValueError('No cross-step training path')
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        x = samples[0]['video'][16:32][None].cuda()
        if x.shape[2]!=model.in_chans:
            x = x[:,:,:1].expand(-1,-1,model.in_chans,-1,-1)
        order = torch.arange(196,device='cuda')[None]
        mask = model.reconstruction_mask(1,'cuda',0,order)
        idx = mask.to(torch.int8).argsort(dim=1,stable=True)[:,:8*19]
        def teacher(v):
            return ep.target(exp.teacher,v,mask,idx)
        stationary = teacher(x[:,:1].expand_as(x))
        torch.testing.assert_close(stationary,torch.zeros_like(stationary),rtol=0,atol=0)
        torch.testing.assert_close(teacher(x),-teacher(x.flip(1)),rtol=0,atol=0)
        torch.testing.assert_close(pixel,active_clip_loss(model,samples,seed),atol=2e-5,rtol=2e-5)
        shorter = [dict(s,video=s['video'][:32]) for s in samples]
        _,early,_ = ep.trajectory(model,exp.teacher,shorter,seed)
        torch.testing.assert_close(early,p[:len(samples)],rtol=1e-5,atol=1e-5)
    constant = unit.mean(0)
    info = dict(source=ar_ec.SOURCE,teacher_signature=probes.signature(exp.teacher),
                rms=float(rms),weight=float(.2*a/b),cases=len(samples),
                primary_memory_grad=float(a),motion_memory_grad=float(b),early_state_grad=float(checks[2]),
                head_grad=float(checks[3]),pairs=len(y),target_constant=constant.tolist(),
                initial_by_transition=measure(p.detach(),y,rms,constant),
                input_hash=digest([(int(s['record_index']),s['frame_indices'].tolist()) for s in samples]))
    print('TRAIN calibration',{k:v for k,v in info.items() if k!='target_constant'},flush=True)
    return info


@torch.no_grad()
def finalize(cfg,ref):
    d = layout(cfg,'EP')
    root = layout(cfg)['result']
    audit = check_exposure(d['result'],ref/'E0',cfg['smoke'])
    path = source(cfg['run']['tag'],'EP')
    exp = build(cfg)
    saved = torch.load(path,map_location='cpu',weights_only=False)
    exp.model.load_state_dict(saved['model'],strict=True)
    exp.model.eval()
    samples = panel(exp)
    cal = exp.calibration
    if digest([(int(s['record_index']),s['frame_indices'].tolist()) for s in samples])!=cal['input_hash']:
        raise ValueError('Motion panel drift')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pixel,p,y = ep.trajectory(exp.model,exp.teacher,samples,exp.seed+400*1000003)
    torch.testing.assert_close(y.square().mean().sqrt(),y.new_tensor(cal['rms']),rtol=1e-5,atol=1e-6)
    final = measure(p,y,cal['rms'],y.new_tensor(cal['target_constant']))
    trainable = [name for name,p in exp.model.named_parameters() if p.requires_grad]
    for epoch in cfg['training']['pin_resume_epochs'] or [1]:
        pin = f'resume_epoch_{epoch:04d}.pt' if not cfg['smoke'] else 'last.pt'
        resume = torch.load(d['ckpt']/pin,map_location='cpu',weights_only=False)
        opt = resume['optimizer']
        slot = opt['param_groups'][0]['params'][trainable.index('ep_head.weight')]
        if (resume['progress']['epoch']!=epoch or 'ep_head.weight' not in resume['model'] or
            slot not in opt['state'] or not opt['state'][slot]['exp_avg'].norm()>0):
            raise ValueError('Incomplete auxiliary resume')
        if epoch==cfg['training']['epochs']:
            for key,value in saved['model'].items():
                if not torch.equal(value,resume['model'][key]):
                    raise ValueError('Final vs resume mismatch: '+key)
        del resume
    clean = saved['model_state_dict']
    if any(key.startswith('ep_head.') for key in clean) or set(clean)!=set(exp.teacher.state_dict()):
        raise ValueError('Training-only state exported')
    exp.teacher.load_state_dict(clean,strict=True)
    export = d['ckpt']/'backbone.pt'
    if not export.exists():
        atomic_torch_save(dict(model=clean,config=dict(model=exp.native_config),epoch=saved['epoch'],
                               parent_sha256=file_hash(path)),export,min_free_gb=6)
    copy = torch.load(export,map_location='cpu',weights_only=False)
    if (copy['parent_sha256']!=file_hash(path) or copy['model'].keys()!=clean.keys()
            or any(not torch.equal(copy['model'][k],v) for k,v in clean.items())):
        raise ValueError('Wrong stripped export')
    metrics = rows(d['result']/'metrics.csv')
    if not all(float(r['train_pairs_per_case'])>0 for r in metrics):
        raise ValueError('No valid transitions')
    audit.update(teacher=read(d['result']/'frozen_integrity.json'),training_file=file_hash(path),inference_hash=file_hash(export),
                 additional_inference_parameters=0)
    diagnostic = dict(scope='same TRAIN calibration panel, not held-out; do not select by auxiliary loss',
                      final_pixel=float(pixel),final_by_transition=final,calibration=cal)
    write_json(root/'mechanism.json',dict(exposure=audit,diagnostic=diagnostic,source=file_hash(export)))
    return export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg = plan(args.tag,smoke)
    if args.action=='plan':
        print(cfg)
        return
    ref = ec.ROOT/'result'/('ar_ec_20261220'+('_smoke' if smoke else ''))
    if any(read(ref/'E0/request.json')['config'][k]!=cfg[k] for k in ('data','training')):
        raise ValueError('Not matching E0')
    lock = layout(cfg)['result']/'calibration.json'
    if not lock.exists():
        write_json(lock,calibrate(cfg))
    cfg['model']['ep_calibration'] = read(lock)
    ec.execute(cfg)
    ec.verify(cfg)
    path = finalize(cfg,ref)
    probes.run(args.tag,smoke,rolling_sources={'EP':path},reference=ref/'probes')


if __name__=='__main__':
    main()
