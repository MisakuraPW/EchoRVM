"""One isolated EM or ES2 continuation and matched frozen transfer against archived controls."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from research_pipeline import ar_ec
from research_pipeline.artifacts import file_hash,verify_done,write_json
from research_pipeline.config import stage_config,validate
from research_pipeline.mae_execution import active_clip_loss
from tools import run_ar_ec as ec,run_ar_ec_probes as probes
from tools.report_ar_ec import rows,read
from utils.final_temporal_training import deterministic_masks

FLAGS = {'EM':'anchor_tube','ES2':'trend_slot'}


def plan(tag,arm,smoke):
    cfg = ec.plan(tag,smoke)
    cfg['stages'] = [dict(id=arm,kind='mae',source=str(ec.SOURCE))]
    cfg['model']['overrides'] = {FLAGS[arm]:True}
    if not smoke:
        cfg['runtime'].update(batch_candidates=[16,32],checkpoint_candidates=[False],
                              thread_candidates=[2,4],probe_updates=4,probe_warmup_updates=1)
    return validate(cfg)


def check_exposure(folder,control,smoke,*,epochs=40):
    columns = ('epoch','successful_updates','observed_frames','visited_windows','window_sequence_sha256','lr')
    def series(root):
        return [tuple(r[k] for k in columns) for r in rows(root/'metrics.csv')]
    a,b = series(folder),series(control)
    if a!=b or not a or (not smoke and (len(a)!=epochs or int(a[-1][1])!=4680 or sum(int(r[2]) for r in a)!=19077760)):
        raise ValueError('Actual SSL sequence or schedule differs from E0')
    return dict(epochs=len(a),updates=int(a[-1][1]),frames=sum(int(r[2]) for r in a),matched=list(columns))


def source(name,arm):
    folder = ec.ROOT/'result'/name/arm
    path = ec.ROOT/'ckpt'/name/arm/'final.pt'
    if not verify_done(folder) or file_hash(path)!=read(folder/'summary.json')['checkpoints']['final.pt']['sha256']:
        raise ValueError('Invalid SSL checkpoint '+arm)
    return path


def experiment(cfg):
    stage = cfg['stages'][0]
    return ar_ec.build(stage_config(cfg,stage),stage,ec.SOURCE,'cuda')


def smoke_audit(cfg):
    exp = experiment(cfg)
    exp.train.set_epoch(400)
    exp.train_mode()
    sample = exp.calibration_samples(1)[0]
    sample['video'] = sample['video'][:64]
    slow = exp._mae([sample])['loss']
    fast = active_clip_loss(exp.model,[sample],42+400*1000003)
    torch.testing.assert_close(slow,fast,atol=2e-5,rtol=2e-5)
    fast.backward()
    grad = exp.model.feature_fusion.cross.proj.weight.grad.norm()
    if not torch.isfinite(grad) or not grad>0:
        raise ValueError('No gradient through reader')
    print('TRAIN normal, fast, reader gradient:',float(slow.detach()),float(fast.detach()),float(grad))


def inputs(sample,model):
    x = sample['video'][None].to(next(model.parameters()).device)
    if x.shape[2]!=model.in_chans:
        x = x[:,:,:1].expand(-1,-1,model.in_chans,-1,-1)
    batch = dict(video=x,record_index=torch.tensor([int(sample['record_index'])]))
    return x,deterministic_masks(model,batch,42+9173)


@torch.no_grad()
def mask_report(model,base,dataset):
    totals = {}
    size = min(len(dataset),32)
    for i in range(size):
        x,masks = inputs(dataset[i],model)
        hidden = masks.view(-1,8,196)
        seen = (~hidden).long().cumsum(0)>0
        repeated = hidden & seen
        if not (repeated.sum(-1)==10*torch.arange(len(hidden),device=x.device)[:,None]).all():
            raise ValueError('EM prior visibility mismatch')
        for name,net in [('E0',base),('EM',model)]:
            out = net(x,masks=masks)
            error = (out['pred'].float()-out['target'].float()).square().mean(-1).view_as(hidden)
            if not torch.equal(hidden,out['mask'].view_as(hidden)) or not error.isfinite().all():
                raise ValueError('EM diagnostic masks or loss')
            for k in range(len(hidden)):
                for group,select in [('seen_hidden',repeated[k]),('always_hidden',hidden[k]&~seen[k])]:
                    key = (name,k,group)
                    total,count = totals.get(key,(0.,0))
                    totals[key] = (total+float(error[k][select].double().sum()),count+int(select.sum()))
    return dict(scope='TRAIN shared EM masks, coordinate history only',cases=size,
                bins=[dict(arm=name,clip=k,group=g,tokens=n,mse=s/n if n else None)
                      for (name,k,g),(s,n) in totals.items()])


def slot_report(model,dataset):
    layer = model.feature_fusion.cross
    stats = []
    @torch.no_grad()
    def monitor(net,args):
        x,context = args
        b,l,c = x.shape
        q = net.q(x).reshape(b,l,net.num_heads,net.head_dim).transpose(1,2)
        k,v = net.kv(context).reshape(b,2,2,net.num_heads,net.head_dim).permute(2,0,3,1,4).unbind(0)
        p = ((q@k.transpose(-2,-1))*net.scale).softmax(-1)[...,1]
        stats.append(dict(second_slot_mean=float(p.mean()),second_slot_std=float(p.std(unbiased=False)),
                          value_rms_difference=float((v[:,:,1]-v[:,:,0]).square().mean().sqrt()),
                          normalized_slot_cosine=float(torch.cosine_similarity(context[:,0],context[:,1]).mean())))
    handle = layer.register_forward_pre_hook(monitor)
    grads = []
    model.requires_grad_(True)
    try:
        for i in range(len(dataset)):
            x,mask = inputs(dataset[i],model)
            if x.shape[1]<32 or torch.equal(x[:,0],x[:,15]):
                continue
            loss = model(x,masks=mask)['loss']
            q,kv = torch.autograd.grad(loss,(layer.q.weight,layer.kv.weight))
            norms = torch.stack([q.norm(),kv[:model.embed_dim].norm()])
            if not (torch.isfinite(norms)&(norms>0)).all():
                raise ValueError('Missing Q/K gradient')
            grads.append(norms.tolist())
            if len(grads)==8:
                break
    finally:
        handle.remove()
        model.requires_grad_(False)
    if not grads or not stats:
        raise ValueError('Missing moving TRAIN clips')
    return dict(scope='TRAIN masked reader, not anatomical slots',extra_fp32_state_bytes=4*model.embed_dim,
                query_key_norms=grads,readers=stats)


def run(tag,arm,action):
    smoke = action=='smoke'
    cfg = plan(tag,arm,smoke)
    name = cfg['run']['tag']
    control = 'ar_ec_20261220'+('_smoke' if smoke else '')
    ref = ec.ROOT/'result'/control
    if action=='plan':
        print(cfg)
        return
    original = read(ref/'E0/request.json')['config']
    if any(original[k]!=cfg[k] for k in ('training','data')) or not verify_done(ref/'probes'):
        raise ValueError('Missing controls or changed E0 data/recipe')
    if smoke:
        smoke_audit(cfg)
    ec.execute(cfg)
    ec.verify(cfg)
    root = ec.ROOT/'result'/name
    audit = check_exposure(root/arm,ref/'E0',smoke)
    path = source(name,arm)
    if not (root/'mechanism.json').exists():
        net = probes.frozen(path)
        if not getattr(net,FLAGS[arm]):
            raise ValueError('Model variant lost on reload')
        dataset = experiment(cfg).val
        if arm=='EM':
            diagnostic = mask_report(net,probes.frozen(source(control,'E0')),dataset)
        else:
            diagnostic = slot_report(net,dataset)
        write_json(root/'mechanism.json',dict(exposure=audit,diagnostic=diagnostic,source=file_hash(path)))
        del net,dataset
    if read(root/'mechanism.json')['source']!=file_hash(path):
        raise ValueError('Stale mechanism report')
    probes.run(tag,smoke,rolling_sources={arm:path},reference=ref/'probes')
    if not verify_done(root/'probes'):
        raise ValueError('Missing transfer seal')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('arm',choices=FLAGS)
    p.add_argument('--tag',required=True)
    args = p.parse_args()
    run(args.tag,args.arm,args.action)
