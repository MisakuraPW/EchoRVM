"""P3: A-R400 to one common VAL checkpoint, locked full video evaluation."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from research_pipeline import ar_p3 as p3
from research_pipeline.artifacts import layout, file_hash, run_lock, mark_done, verify_done, write_json
from tools import run_ar_t11 as ref, run_ar_jalign as report, run_ar_joint_stream as parent
from tools.run_patch8_stage_a import read,lock_selection
from utils.checkpoint import atomic_torch_save

ROOT = parent.FS/'outputs_ar_p3'


def plan(tag,smoke,arm='P3'):
    cfg,_ = parent.plan(tag,smoke)
    stage = cfg['stages'][0]
    assert file_hash(stage['template'])==p3.SSL and file_hash(ref.BASE/'DONE.json')==ref.SEAL
    assert file_hash(ref.CKPT/'T6.pt')==ref.SOURCE and verify_done(ref.BASE)
    baseline = read(ref.BASE/'val.json')['metrics']['T6']
    anchor = dict(instant=baseline['instant'],dice=baseline['dice_mean'])
    root = ROOT.with_name('outputs_ar_'+arm.lower())
    cfg.update(adapter='research_pipeline.ar_p3:build',run=dict(root=str(root),tag=tag+('_smoke' if smoke else '')),
               stages=[dict(id=arm,kind='joint',mode='finetune',source=stage['template'],anchor=anchor)])
    cfg['training'].update(epochs=1 if smoke else 20,patience=None if smoke else 6,
        min_epochs=0 if smoke else 10,lr=3e-5,warmup_epochs=0 if smoke else 4,
        lr_schedule='cosine',tensorboard=False)
    cfg['runtime'].update(batch_candidates=[2,4,8],thread_candidates=[2],checkpoint_candidates=[False],
                          probe_updates=3,probe_warmup_updates=1,min_free_gb=8)
    return report.validate(cfg)


def probe(exp):
    net = exp.model.eval()
    exp.train.set_epoch(0)
    i = next(i for i,(_,ts,n,_) in enumerate(exp.train.records)
             if exp.train.labels[i] is not None and ts and 128<=n<=224)
    samples = [exp.train[i]]
    twin = getattr(net.backbone,'dynamics',None)=='twin'
    moving = hasattr(net.ef,'field')
    balance = hasattr(net.ef,'balance')
    if twin or moving or balance:
        samples = [next(s for s in (exp.train[j] for j,(_,targets,n,_) in enumerate(exp.train.records)
                   if exp.train.labels[j] is not None and targets and 128<=n<=224)
                   if max(s['targets'])>=16 and s['targets'][0]//2!=s['targets'][1]//2)]
    opt = torch.optim.AdamW(exp.optimizer_groups(),weight_decay=.01)
    check = {}
    detail = hasattr(net,'pair_detail')
    query = hasattr(net.ef,'rquery')
    chord = hasattr(net.ef,'chord')
    if chord:
        samples = [next(s for s in (exp.train[j] for j,(key,ts,n,_) in enumerate(exp.train.records)
                    if key in exp.chord_pairs and n>=128) if max(s['targets'])<128)]
    for step in range(3 if detail or query else 2):
        opt.zero_grad(set_to_none=True)
        reader = (p3.ar_qef.Reader if getattr(net.ef,'qef',False) else p3.FullMass)(trace=True)
        ranks = {} if twin else None
        motion = {} if moving else None
        polarity = {} if balance else None
        states = []
        pred,z = p3.js.forward(net,samples,recompute=True,ef_reader=reader,ranks=ranks,motion=motion,polarity=polarity,
                              state_observer=(lambda s,t,ids: states.append(s)) if chord else None)
        f = p3.final_loss(net,samples,z)
        with torch.no_grad():
            actual,_ = p3.live.packed(net,samples)
            torch.testing.assert_close(pred[0],actual[0][:len(pred[0])],atol=.0001,rtol=0)
        if not step:
            g = torch.autograd.grad(f,[net.seg.head.weight,net.refiner.layers[-1].weight],retain_graph=True)
            check.update(seg=float(g[0].norm()),jf=float(g[1].norm()))
        elif step==1:
            g = torch.autograd.grad(pred[0][4],[reader.trace[0],*net.backbone.memory.parameters()],
                                    allow_unused=True,retain_graph=True)
            check.update(retired=float(g[0][:,:16].norm()),
                         writer=float(sum(x.square().sum() for x in g[1:] if x is not None).sqrt()))
            if hasattr(net.backbone,'orbit'):
                for name,task in [('orbit_ef',pred[0][-1]),('orbit_seg',f)]:
                    if name=='orbit_seg' and max(samples[0]['targets'])<16:
                        continue
                    check[name] = float(torch.autograd.grad(task,net.backbone.orbit.out.weight,retain_graph=True)[0].norm())
        elif query:
            q = net.ef.rquery
            g = torch.autograd.grad(pred[0][-1],[q.query.weight,q.key.weight],retain_graph=True)
            check.update(query=float(g[0].norm()),key=float(g[1].norm()))
        else:
            check['u3_ef'] = float(net.pair_detail.ef.weight.norm().detach())
            check['u3_seg'] = float(net.pair_detail.mask.weight.norm().detach())
            check['u3_patch'] = float(torch.autograd.grad(f,net.pair_detail.patch.weight,retain_graph=True)[0].norm())
        e,s = p3.js.parts(samples,pred,z)
        if isinstance(reader,p3.ar_qef.Reader):
            e = reader.loss(samples)*exp.qef_scale
        loss = e/4+(s+f)/.16
        if chord:
            c = net.ef.chord
            aux = p3.ar_rchord.auxiliary(net.ef,reader,samples,exp.chord_pairs)
            if not step:
                g = torch.autograd.grad(aux,[c.shape.weight,c.delta.weight],retain_graph=True)
                check.update(shape=float(g[0].norm()),delta=float(g[1].norm()))
            else:
                g = torch.autograd.grad(pred[0][4],[c.delta.weight,states[7]],retain_graph=True)
                check.update(ef_delta=float(g[0].norm()),ef_current=float(g[1].norm()))
            loss = loss+.06*aux
        if balance:
            b = net.ef.balance
            aux = p3.phase_balance.training(net.ef,samples,polarity)
            check['anchor'] = float(torch.autograd.grad(aux,b.polarity.weight,retain_graph=True)[0].norm())
            if step:
                g = torch.autograd.grad(pred[0][-1],[b.polarity.weight,b.delta.weight],retain_graph=True)
                check.update(ef_p=float(g[0].norm()),ef_contrast=float(g[1].norm()))
            loss = loss+.04*aux
        if moving:
            field = net.ef.field
            tr = field.transfer(samples,motion)
            check['transport_grad'] = float(torch.autograd.grad(tr,field.key.weight,retain_graph=True)[0].norm())
            if step:
                grads = torch.autograd.grad(pred[0][-1],[motion['anchor'],field.key.weight],retain_graph=True)
                check.update(anchor=float(grads[0].norm()),key=float(grads[1].norm()))
            loss = loss+.2*tr
        if twin:
            from models.twin_state import order_loss
            loss = loss+.05*order_loss(samples,ranks)
            if step==1:
                for key,task in [('ef',pred[0][4]),('seg',f)]:
                    gradients = torch.autograd.grad(task,[net.backbone.rank[-1].weight,*net.backbone.memory.parameters()],
                                                    retain_graph=True,allow_unused=True)
                    check[key+'_rank'] = float(gradients[0].norm())
                    check[key+'_state'] = float(sum(g.square().sum() for g in gradients[1:] if g is not None).sqrt())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    assert all(0<v<float('inf') for v in check.values()),check
    print('TRAIN gradients',check)
    return check


def gate(val,arm='P3'):
    def diff(section,key):
        return section[arm][key]-section['T6'][key]
    m = diff(val['metrics'],'instant')
    d,g = [100*diff(val['metrics'],key) for key in ('dice_mean','dice_global_mean')]
    full = val['full_video']['all']
    last,instant = [full[arm][k]['mae']-full['T6'][k]['mae'] for k in ('last_real','instant')]
    return dict(M=m,last=last,instant=instant,dice_pp=d,global_pp=g,
                eligible=max(m,last,instant)<=.03 and min(d,g)>=-.05)


def p3_gate(dest, result, arm):
    import csv
    import statistics
    base = ROOT/'result/ar_p3_20261226_evaluation'
    assert file_hash(base/'DONE.json')=='9f27148e9756668db74b4f551c453b09d23d289e6c5dd0afaf3f1c848ae9ec4a'
    assert verify_done(base)
    def errors(root, arm):
        with (root/'val_ef.csv').open(encoding='utf-8-sig') as stream:
            return {(r['case'],int(r['end']),int(r['nframes']),float(r['target']),float(r['T6'])):
                    abs(float(r[arm])-float(r['target'])) for r in csv.DictReader(stream)}
    a,b = errors(base,'P3'),errors(dest,arm)
    assert len(a)==9839 and a.keys()==b.keys()
    old = gate(read(base/'val.json'))
    change = {k:result[k]-old[k] for k in ('M','instant','last','dice_pp','global_pp')}
    change['late192'] = statistics.mean(b[k]-a[k] for k in a if k[2]>=192 and 144<=k[1]<=192)
    change['low128'] = statistics.mean(b[k]-a[k] for k in a if k[2]>=128 and 80<=k[1]<=128 and k[3]<50)
    change['eligible'] = (change['M']<=-.05 and max(change['instant'],change['last'])<=.02
                          and max(change['late192'],change['low128'])<=.05
                          and min(change['dice_pp'],change['global_pp'])>=-.05)
    if arm in ('DMove','AOrbit','CBalance','RQuery','Reach','RChord'):
        def dice_route(d):
            return min(d['dice_pp'],d['global_pp'])>=.05 and max(d['M'],d['instant'],d['last'])<=.03
        change['eligible'] |= dice_route(change)
        t6 = errors(dest,'T6')
        result['late192'] = statistics.mean(b[k]-t6[k] for k in b if k[2]>=192 and 144<=k[1]<=192)
        result['low128'] = statistics.mean(b[k]-t6[k] for k in b if k[2]>=128 and 80<=k[1]<=128 and k[3]<50)
        result['eligible'] = dice_route(result) or (result['M']<=-.05 and max(result['instant'],result['last'])<=.02
            and max(result['late192'],result['low128'])<=.05 and min(result['dice_pp'],result['global_pp'])>=-.05)
    result['vs_P3'] = change
    return result


@torch.no_grad()
def evaluate(models,data,dest,anchor,split,smoke,arm):
    if split=='test':
        assert not smoke and read(dest/'TEST_LOCK.json')['val']==file_hash(dest/'val.json')
    rows = {k:[] for k in models}
    regional = {} if arm=='RChord' and split=='val' and not smoke else None
    for i in range(0,len(data),8):
        batch = [data[j] for j in range(i,min(i+8,len(data)))]
        for k,net in models.items():
            result = p3.live.packed(net,batch,regional128=regional if k=='JAlign' else None)
            rows[k].extend(p3.js.rows_for(batch,*result))
        if i%128==0:
            print(split,i,len(data))
    out = ref.names(report.summarize(rows,data,anchor,dest,split,True),arm)
    if not smoke:
        old = read(ref.BASE/(split+'.json'))
        assert out['coverage']==old['coverage']
        for k in ('instant','dice_mean','dice_global_mean','mae_pp'):
            assert out['metrics']['T6'][k]==old['metrics']['T6'][k]
        if split=='val':
            out['replay'] = ref.replay(dest,rows,data,arm)
            if regional is not None:
                out['regional128'] = p3.ar_rchord.validation_receipt(
                    regional,data,models['JAlign'].ef.chord.stats)
    write_json(dest/(split+'.json'),out)


@torch.no_grad()
def detail_mirror(net,x):
    online = p3.live.Live(net)
    sample = dict(video=x[0],nframes=x.size(1),ef=0.,targets=(0,1))
    reader = p3.ar_qef.Reader() if getattr(net.ef,'qef',False) else p3.FullMass()
    pred,_ = p3.js.forward(net,[sample],ef_reader=reader,max_clips=x.size(1)//16)
    ys = []
    for clip in x.split(16,1):
        _,y = online.push(clip)
        if y is not None:
            ys.append(y[0])
    error = (torch.stack(ys)-pred[0]).abs().max().item()
    assert error<=1e-4 and online.storage()==p3.live.expected_live_bytes(net)
    masks,y = online.flush(x[:,:13])
    assert y is None and masks.size(1)==13
    return dict(max_abs_pp=error,reads=len(ys),bytes=online.storage(),real_tail=13)


@torch.no_grad()
def motion_check(net,data):
    data.set_epoch(0)
    ids = [i for i,(_,t,n,_) in enumerate(data.records) if len(t)==2 and
           t[0]//2!=t[1]//2 and data.labels[i] is not None and 64<=n<=192][:4]
    samples = [data[i] for i in ids]
    motion,reader,stats = {},p3.FullMass(trace=True),{}
    balance = hasattr(net.ef,'balance')
    pred,_ = p3.js.forward(net,samples,ef_reader=reader,**({'polarity':motion} if balance else {'motion':motion}))
    actual,_ = p3.live.packed(net,samples)
    for a,b in zip(pred,actual):
        torch.testing.assert_close(a,b[:len(a)],atol=.0001,rtol=0)
    if balance:
        p3.phase_balance.training(net.ef,samples,motion,stats)
        head = net.ef
        x,a = head.balance.moments(head,head.project(reader.trace[0]),p3.live.positions(head))
        h = (x*a.softmax(1)).sum(1)
        base,delta = head.balance.terms(head,h)
        stats.update(support=float(h[:,-1].mean()),contrast_ratio=float(delta.norm()/base.norm().clamp_min(1e-8)))
        return stats
    net.ef.field.transfer(samples,motion,stats)
    desc = reader.trace[0]
    z = net.ef.project(desc)
    stats.update(displacement_rms=float(desc[...,384:].square().mean().sqrt()),
                 content_rms=float(z[...,:48].square().mean().sqrt()),
                 motion_rms=float(z[...,48:].square().mean().sqrt()))
    assert min(stats['content_rms'],stats['motion_rms'])>0
    return stats


def run(cfg,smoke):
    arm = cfg['stages'][0]['id']
    paths = layout(cfg,arm)
    source_hash = cfg['stages'][0].get('continuation_sha',p3.SSL)
    dest = Path(cfg['run']['root'])/'result'/(cfg['run']['tag']+'_evaluation')
    files = ['protocol.json','mirror.json','val.json','metrics.csv']
    if not smoke:
        files += ['TEST_LOCK.json','decision.json','test.json','val_ef.csv','val_seg.csv','timing.json']
    if not verify_done(paths['result']):
        if smoke:
            write_json(layout(cfg)['result']/'TRAIN_check.json',probe(parent.experiment(cfg)))
        report.execute(cfg)
    assert verify_done(paths['result'])
    with run_lock(dest):
        if not verify_done(dest):
            exp = parent.experiment(cfg)
            exp.model.cpu()
            sel = read(paths['result']/'summary.json')
            best = paths['ckpt']/sel['best_file']
            assert file_hash(best)==sel['checkpoints'][best.name]['sha256']
            snap = torch.load(best,map_location='cpu',weights_only=False)
            path = paths['ckpt']/(arm+'.pt')
            if not path.exists():
                version = dict(P3=p3.VERSION,U3=p3.DETAIL_VERSION,R4=p3.TWIN_VERSION,U5=p3.PAIR_VERSION,
                               QEF=p3.ar_qef.VERSION,DMove=p3.dense_motion.VERSION,AOrbit=p3.ORBIT_VERSION,
                               CBalance=p3.phase_balance.VERSION,RQuery=p3.ar_rquery.VERSION,Reach=p3.VERSION,
                               RChord=p3.ar_rchord.VERSION)[arm]
                atomic_torch_save(dict(version=version,model=snap['model'],source=source_hash,parent=p3.SSL,
                                       config=exp.native_config,eps=exp.model.seg.norm.eps),path)
            candidate = p3.load(path,'cuda')
            assert all(torch.equal(v.cpu(),snap['model'][k]) for k,v in candidate.state_dict().items())
            proof = dict(source=source_hash,epoch=sel['selected_epoch'],reference=ref.SOURCE,
                         best=file_hash(best),bundle=file_hash(path),smoke=smoke)
            if arm=='QEF':
                proof['calibration'] = cfg['stages'][0]['calibration']
            lock_selection(dest/'protocol.json',proof)
            ref.shutil.copyfile(paths['result']/'metrics.csv',dest/'metrics.csv')
            manifest = p3.js._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])
            case = next(c for c in manifest['train'] if c['frames']>=256)
            x = report.jm.frames(case,0,256)[None].cuda()
            trace = []
            if arm=='R4':
                def record(w,state,logits):
                    trace.append(dict(key0=float(w.mean()),token_std=float(w.std(1,unbiased=False).mean()),
                         separation=float((state[:,0]-state[:,1]).square().mean().sqrt()),
                         write_std=float(logits.sigmoid().std(1,unbiased=False).mean())))
                candidate.backbone.observe = record
            mirror = detail_mirror(candidate,x) if arm in ('U3','U5','QEF','DMove','AOrbit','CBalance','RQuery','Reach','RChord') else report.jr.mirror(candidate,candidate,x)
            if arm=='RQuery':
                mirror['train_diagnostics'] = p3.ar_rquery.diagnostic(candidate,x)
            if arm=='RChord':
                proof_stats = candidate.ef.chord.stats.cpu()
                assert torch.equal(proof_stats,exp.model.ef.chord.stats.cpu())
                stats = dict(train_stats=proof_stats.tolist())
                exp.train.set_epoch(0)
                ids = [i for i,(key,ts,n,_) in enumerate(exp.train.records)
                       if key in exp.chord_pairs and n>=128 and max(ts)<128][:8]
                panel = [exp.train[i] for i in ids]
                reader = p3.FullMass()
                with torch.no_grad():
                    p3.js.forward(candidate,panel,ef_reader=reader)
                    p3.ar_rchord.auxiliary(candidate.ef,reader,panel,exp.chord_pairs,stats)
                mirror['train_diagnostics'] = stats
            if arm in ('DMove','CBalance'):
                mirror['train_diagnostics'] = motion_check(candidate,exp.train)
            if arm=='R4':
                candidate.backbone.observe = None
                mirror['train_first_256_clip_reads'] = trace[::2]
            write_json(dest/'mirror.json',mirror)
            models = dict(JR=p3.live.load(ref.CKPT/'T6.pt','cuda'),JAlign=candidate)
            anchor = cfg['stages'][0]['anchor']
            if not (dest/'val.json').exists():
                evaluate(models,exp.val,dest,anchor,'val',smoke,arm)
            if not smoke:
                write_json(dest/'timing.json',ref.names(report.timing(models,x),arm))
                decision = gate(read(dest/'val.json'),arm)
                lock_selection(dest/'decision.json',p3_gate(dest,decision,arm) if arm in ('QEF','DMove','AOrbit','CBalance','RQuery','Reach','RChord') else decision)
                lock_selection(dest/'TEST_LOCK.json',dict(proof,val=file_hash(dest/'val.json')))
                if not (dest/'test.json').exists():
                    evaluate(models,parent.heldout(cfg,exp),dest,anchor,'test',False,arm)
            mark_done(dest,files)
        if not smoke:
            ref.recipe.archive(dest,files)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=report.safe_name)
    parser.add_argument('--arm',choices=['P3','U3','R4','QEF','DMove','CBalance','RQuery','Reach','RChord'],default='P3')
    args = parser.parse_args()
    cfg = plan(args.tag,args.action=='smoke',args.arm)
    if args.action!='plan':
        if args.arm=='QEF':
            path = Path(cfg['run']['root'])/'result'/(args.tag+'_scale.json')
            if not path.exists():
                if args.action!='smoke':
                    raise ValueError('Run QEF TRAIN smoke first')
                calibration = p3.ar_qef.calibrate(parent.experiment(plan(args.tag,False)))
                path.parent.mkdir(parents=True,exist_ok=True)
                lock_selection(path,calibration)
                torch.cuda.empty_cache()
            cfg['stages'][0]['calibration'] = read(path)
            print('TRAIN calibration',read(path))
        run(cfg,args.action=='smoke')
    else:
        print(cfg['training'])
