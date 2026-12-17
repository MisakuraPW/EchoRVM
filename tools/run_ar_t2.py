"""T2: supervised time difference at the pixel exit only. FP32 throughout."""
import argparse
import gc
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from research_pipeline.ar_joint import Joint
from research_pipeline.ar_natural_seg import NaturalVideos,observations
from research_pipeline.ar_t2 import TwoTimes,grid,folded,choose,accepted,mask_loss,FORMAT
from research_pipeline.artifacts import file_hash,mark_done,verify_done,write_json,run_lock
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools.run_ar_joint_stream import OUTPUT as JOINT,SEG,S1,STAGE,TAG
from tools.run_ar_natural_seg import paired,pair_stats
from tools.run_ar_rolling import FS,model,opaque
from tools.evaluate_patch8_test import locked_checkpoint
from tools.run_patch8_stage_a import lock_selection,read
from utils.checkpoint import atomic_torch_save
from utils.final_temporal_data import _load_manifest,build_manifest

ROOT = FS/'outputs_ar_t2'
JS = 'ar_joint_stream_20261217'


def plan():
    shared = JOINT/'result'/JS/'joint_stream'
    stamps = read(shared/'DONE.json')
    for k in ('timing.json','decision.json','val.json'):
        if file_hash(shared/k)!=stamps[k]:
            raise ValueError('Unsealed JS1')
    decision = read(shared/'decision.json')
    valid = abs(decision['epoch_J']-decision['J'])<=.02
    source = choose(decision['J'],valid,read(shared/'timing.json'))
    _,_,s0,req = locked_checkpoint(STAGE,TAG,'seg_full_coverage_ft')
    ckpt = locked_checkpoint(JOINT,JS,'JS1')[2] if source=='JS1' else s0
    protocol = dict(source=source,sha256=file_hash(ckpt),js1_val_score=decision['J'],
        js1_replay_agrees=valid,version=FORMAT,code=[file_hash(__file__),file_hash(Path(__file__).parents[1]/'research_pipeline/ar_t2.py')],
        train='d only, AdamW lr=.001 wd=.01, effective 128 patients, seed=42, 20 epochs, patience=5, FP32',
        select='earliest maximum VAL patient Dice, new weights only; TEST locked',
        gate='VAL patient >=.03 pp, global >=-.03, both offsets and area phases >=-.10',
        terminal='right repeat only at EOS; odd final true frame is offset 0, drop copied frame',
        extraction='no augmentation, TRAIN through last target clip; full VAL/TEST through EOS')
    return protocol,ckpt,s0,req['config']['data']


def load_net(protocol,path,s0):
    seg = model(s0,'seg',torch.device('cpu'))
    if protocol['source']=='JS1':
        ef = model(locked_checkpoint(STAGE,TAG,'ef_l1_ft')[2],'ef',torch.device('cpu'))
        net = Joint(ef.backbone,ef.head,seg.head)
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
    else:
        net = seg
    return net.cuda().eval().requires_grad_(False)


def decoder(net):
    return net.seg if hasattr(net,'seg') else net.head


def features(dec,tokens):
    z = dec.encoder_to_decoder(tokens)+dec.pos_embed.to(tokens)
    for block in dec.blocks:
        z = block(z)
    return dec.norm(z)


def audit(a,b):
    diff = (a-b).abs()
    mismatched = (a>0)!=(b>0)
    if not torch.isfinite(diff).all() or diff.max()>.001:
        raise ValueError('Unexpected numerical drift')
    return dict(max_margin=float(diff.max()),max_prob=float((a.sigmoid()-b.sigmoid()).abs().max()),
                mismatch=int(mismatched.sum()),pixels=a.numel())


@torch.no_grad()
def extract(net,data,name,cache_device):
    """One native trajectory, decoder only on labelled planes for TRAIN."""
    dec = decoder(net)
    n = len(data)
    if any(len(r[1])!=2 for r in data.records):
        raise ValueError('Expected two real targets for each patient')
    zbuf = torch.empty((n,2,196,192),device=cache_device)
    labels = torch.empty((n,2,112,112),device=cache_device,dtype=torch.bool)
    offsets = torch.empty((n,2),device=cache_device,dtype=torch.long)
    original = torch.empty((n,2,112,112),device='cpu')
    meta = []
    start = time.perf_counter()
    check = None
    for begin in range(0,n,8):
        samples = [data[i] for i in range(begin,min(n,begin+8))]
        order = sorted(range(len(samples)),key=lambda i:-len(samples[i]['video']))
        prev = None
        count = 0
        for t in range(0,len(samples[order[0]]['video']),16):
            live = [i for i in order if len(samples[i]['video'])>t]
            x = torch.stack([samples[i]['video'][t:t+16] for i in live]).cuda()
            out = net.backbone.stream_clip(x,None if prev is None else prev[:len(live)])
            prev = out['final_state']
            active = [(k,i,j,(f-t)//2) for k,i in enumerate(live)
                      for j,f in enumerate(samples[i]['targets']) if t<=f<t+16]
            if not active and data.train:
                continue
            a = out['features']
            tokens = torch.stack([a[k,l] for k,_,_,l in active]) if data.train else a.flatten(0,1)
            z = features(dec,tokens)
            old = grid(dec.head(z))
            if check is None:
                dense = dec(a.flatten(0,1),14)
                ref = torch.stack([dense[k*8+l] for k,_,_,l in active]) if data.train else dense
                check = audit(old[:,1]-old[:,0],ref[:,1]-ref[:,0])
            for r,(k,i,j,l) in enumerate(active):
                idx = r if data.train else 8*k+l
                zbuf[begin+i,j].copy_(z[idx])
                original[begin+i,j].copy_(old[idx,1]-old[idx,0])
                count += 1
        if count!=2*len(samples):
            raise ValueError('Missing supervision')
        for i,s in enumerate(samples):
            labels[begin+i].copy_(s['mask'].bool())
            offsets[begin+i].copy_(torch.tensor([f%2 for f in s['targets']]))
            meta.append({k:v for k,v in s.items() if k not in ('video','frame_indices','mask')})
        if begin%256==0 or begin+8>=n:
            print('extract',name,min(n,begin+8),n,round(time.perf_counter()-start,1),'s',flush=True)
    return dict(z=zbuf,y=labels,offsets=offsets,original=original,meta=meta,
                summary=dict(coverage=data.stats(),decoder_audit=check,seconds=time.perf_counter()-start,
                  bytes=sum(v.numel()*v.element_size() for v in (zbuf,labels,offsets,original)),
                  feature_device=str(cache_device),offset1=int(offsets.sum())))


def batch(cache,ix):
    return tuple(cache[k][ix].flatten(0,1).cuda() for k in ('z','y','offsets'))


def update(head,cache,indices,micro,opt):
    opt.zero_grad(set_to_none=True)
    value = 0.
    for ix in indices.split(micro):
        z,y,o = batch(cache,ix)
        loss = mask_loss(head.labeled(z,o),y).view(-1,2).mean(1).sum()/len(indices)
        loss.backward()
        value = value+loss.detach()
    norm = head.delta.weight.grad.norm()
    if not torch.isfinite(norm) or norm<=0 or not torch.isfinite(value):
        raise ValueError('Bad gradient or loss')
    opt.step()
    return float(value),float(norm)


def tune(head,cache):
    candidates = sorted(set(min(len(cache['meta']),k) for k in [32,64,128]))
    rates = {}
    initial = {k:v.clone() for k,v in head.delta.state_dict().items()}
    ix = torch.arange(min(128,len(cache['meta'])))
    for micro in candidates:
        opt = torch.optim.AdamW(head.delta.parameters(),lr=.001,weight_decay=.01)
        try:
            update(head,cache,ix,micro,opt)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                update(head,cache,ix,micro,opt)
            torch.cuda.synchronize()
            rates[str(micro)] = 5*len(ix)/(time.perf_counter()-start)
        except torch.cuda.OutOfMemoryError:
            head.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        finally:
            head.delta.load_state_dict(initial)
    if not rates:
        raise RuntimeError('No safe micro-batch')
    return dict(micro=int(max(rates,key=rates.get)),patients_per_second=rates)


@torch.no_grad()
def evaluate(head,cache,full=False):
    packed = head.fold()
    results,checks = [],[]
    for i in range(0,len(cache['meta']),64):
        z,y,o = batch(cache,slice(i,i+64))
        v = folded(z,packed)
        if full:
            checks.append(audit(head.margins(z),v))
        results.append(v[torch.arange(len(o),device=z.device),o].view(-1,2,112,112).cpu())
    pred = torch.cat(results)
    pos = pred>0
    gt = cache['y'].cpu()
    dice = 2*(pos & gt).sum((-2,-1)).double()/(pos.sum((-2,-1))+gt.sum((-2,-1))).clamp_min(1)
    info = dict(dice=float(dice.mean()),global_dice=float(2*(pos & gt).sum()/(pos.sum()+gt.sum())))
    if full:
        info['fold_audit'] = dict(max_margin=max(r['max_margin'] for r in checks),
            max_prob=max(r['max_prob'] for r in checks),mismatch=sum(r['mismatch'] for r in checks),
            pixels=sum(r['pixels'] for r in checks))
    return pred,info


@torch.no_grad()
def panel(net,head,data,dest):
    dec,packed = decoder(net),head.fold()
    eligible = sorted((opaque(r[0]),i) for i,r in enumerate(data.records) if r[2]>=128)[:32]
    rows = []
    for case,i in eligible:
        state = None
        x = data[i]['video'][None,:128].cuda()
        for j,clip in enumerate(x.split(16,1)):
            out = net.backbone.stream_clip(clip,state)
            state = out['final_state']
            z = features(dec,out['features'].flatten(0,1))
            orig = grid(dec.head(z)).argmax(1)
            pair = folded(z,packed)>0
            changed = (pair[:,0]!=pair[:,1]).flatten(1).sum(1)
            for k,(a,b,d) in enumerate(zip(orig.flatten(1).sum(1).tolist(),pair.flatten(2).sum(2).tolist(),changed.tolist())):
                rows.append(dict(case=case,f=16*j+2*k,repeat_area=a,even_area=b[0],odd_area=b[1],changed_pixels=d))
    csv_rows(dest/'val_panel.csv',rows)
    write_json(dest/'panel.json',dict(n=len(eligible),first_real_frames=128,pairs=len(rows),
        selection='first 32 by opaque case, VAL >=128 frames, no label filters',
        original_repeat_rate=1.,new_repeat_rate=sum(r['changed_pixels']==0 for r in rows)/len(rows)))


def fit(head,train,val,dest,ckpt,identity,smoke):
    last = ckpt/'last.pt'
    saved = torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
    if saved and saved['identity']!=identity:
        raise ValueError('Restart with same T2 protocol')
    config = saved['runtime'] if saved else tune(head,train)
    write_json(dest/'runtime.json',config)
    opt = torch.optim.AdamW(head.delta.parameters(),lr=.001,weight_decay=.01)
    history,best,bad = [],None,0
    if saved:
        history,best,bad = saved['history'],saved['best'],saved['bad']
        head.delta.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
    print('tune',config,flush=True)
    for ep in range(len(history)+1,(1 if smoke else 20)+1):
        if bad>=5:
            break
        start = time.perf_counter()
        perm = torch.randperm(len(train['meta']),generator=torch.Generator().manual_seed(42+ep))
        total = 0.
        for j,ix in enumerate(perm.split(128)):
            loss,grad = update(head,train,ix,config['micro'],opt)
            total += len(ix)*loss
            if j==0 and ep==1:
                print('formal head update 1' if not smoke else 'smoke update',loss,grad,flush=True)
        _,stat = evaluate(head,val)
        row = dict(epoch=ep,train_loss=total/len(perm),seconds=time.perf_counter()-start,**stat)
        history.append(row)
        print('T2',row,flush=True)
        if best is None or stat['dice']>best['dice']:
            best = dict(epoch=ep,dice=stat['dice'],model={k:v.detach().cpu().clone() for k,v in head.delta.state_dict().items()})
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(identity=identity,history=history,best=best,bad=bad,
            model=head.delta.state_dict(),opt=opt.state_dict(),runtime=config),last)
        csv_rows(dest/'metrics.csv',history)
    head.delta.load_state_dict(best['model'])
    csv_rows(dest/'metrics.csv',history)
    export = ckpt/'t2_pixel_exit.pt'
    if not export.exists():
        atomic_torch_save(dict(source=identity['sha256'],epoch=best['epoch'],**head.fold()),export)
    stored = torch.load(export,map_location='cpu',weights_only=False)
    if (stored['source']!=identity['sha256'] or stored['epoch']!=best['epoch'] or stored['format']!=FORMAT or
            any(not torch.equal(stored[k],head.fold()[k].cpu()) for k in ('weight','bias'))):
        raise ValueError('Export disagrees with selected margins')
    return dict(epoch=best['epoch'],dice=best['dice'],trained_epochs=len(history),sha256=file_hash(export))


@torch.no_grad()
def timing(net,head,data):
    dec = decoder(net)
    sample = next(i for i,r in enumerate(data.records) if r[2]>=128)
    x = data[sample]['video'][:128][None].cuda()
    packed = head.fold()
    def run(new):
        state,cache,outputs = None,[],[]
        torch.cuda.synchronize()
        start = time.perf_counter()
        for clip in x.split(16,1):
            out = net.backbone.stream_clip(clip,state)
            state = out['final_state']
            tokens = out['features'].flatten(0,1)
            if new:
                labels = (folded(features(dec,tokens),packed)>0).flatten(0,1)
            else:
                labels = (dec(tokens,14).argmax(1)==1).repeat_interleave(2,0)
            if hasattr(net,'ef'):
                cache = cache[-3:]+[out['frame_outputs'].mean(2)]
                if len(cache)==4:
                    outputs.append(net.ef(torch.cat(cache,1),0))
            del labels,out
        torch.cuda.synchronize()
        return (time.perf_counter()-start)*1000,outputs,tokens
    scores = {'old':[],'T2':[]}
    decode = {'old':[],'T2':[]}
    for i in range(-3,20):
        values = {}
        for name in (list(scores) if i%2 else reversed(scores)):
            elapsed,values[name],tokens = run(name=='T2')
            torch.cuda.synchronize()
            start = time.perf_counter()
            if name=='T2':
                folded(features(dec,tokens),packed)
            else:
                dec(tokens,14)
            torch.cuda.synchronize()
            if i>=0:
                scores[name].append(elapsed)
                decode[name].append((time.perf_counter()-start)*1000)
        if any(not torch.equal(a,b) for a,b in zip(values['old'],values['T2'],strict=True)):
            raise ValueError('EF changed')
    return dict(total_ms={k:np.percentile(v,[50,95]).tolist() for k,v in scores.items()},
                decode_ms={k:np.percentile(v,[50,95]).tolist() for k,v in decode.items()},
                ef_bitwise_equal=True if hasattr(net,'ef') else None,
                method='FP32 B1 128 frames, full stream and individual L16 decoder, 20 pairs p50/p95')


def compare(head,cache,split,dest):
    pred,details = evaluate(head,cache,True)
    def rows(margins):
        values = []
        for i in range(0,len(pred),64):
            batch = [dict(m,video=range(m['nframes']+m['pad']),mask=y)
                     for m,y in zip(cache['meta'][i:i+64],cache['y'][i:i+64].cpu())]
            v = margins[i:i+64].flatten(0,1)
            values.extend(observations(torch.stack([torch.zeros_like(v),v],1),batch))
        return values
    out,stats = paired(rows(cache['original']),rows(pred))
    for k in (0,1):
        sub = [r for r in out if r['f']%2==k]
        if sub:
            stats['offset'+str(k)] = pair_stats(sub)
    details['quantiles'] = {}
    for name in ('S0','S1'):
        details['quantiles']['original' if name=='S0' else 'T2'] = np.percentile(
            np.array([r[name+'_dice'] for r in out]).reshape(-1,2).mean(1),[10,25,50,75,90]).tolist()
    if abs(stats['all']['S1']-details['dice'])>1e-9:
        raise ValueError('Scoring differs from selection')
    rename = lambda d:{k.replace('S0','original').replace('S1','T2'):v for k,v in d.items()}
    if split=='val':
        csv_rows(dest/'val_frames.csv',[rename(r) for r in out])
    details.update(cache['summary'])
    details['stats'] = {k:rename(v) for k,v in stats.items()}
    write_json(dest/(split+'.json'),details)
    print(split,details['stats']['all'],flush=True)
    return stats


def data_for(manifest,split,cfg,smoke):
    data = NaturalVideos(manifest,split,cfg['seed'],cfg['augmentation'] if split=='train' else None,
                         limit=16 if smoke else None,allow_test=split=='test')
    data.aug = None
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','smoke','run'])
    p.add_argument('--tag',type=safe_name,required=True)
    args = p.parse_args()
    protocol,path,s0,cfg = plan()
    print(protocol,flush=True)
    if args.action=='plan':
        return
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    smoke = args.action=='smoke'
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(ROOT).free<1024**3:
            raise OSError('Insufficient disk')
        m = _load_manifest(cfg['coverage_manifest'])
        if 'test' in m or set(c['patient'] for c in m['train'])&set(c['patient'] for c in m['val']):
            raise ValueError('Split violation')
        protocol.update(smoke=smoke,manifest_sha=file_hash(cfg['coverage_manifest']))
        lock_selection(dest/'protocol.json',protocol)
        train,val = [data_for(m,k,cfg,smoke) for k in ('train','val')]
        if not smoke and (len(train),len(val))!=(7460,1288):
            raise ValueError('Wrong supervision')
        net = load_net(protocol,path,s0)
        head = TwoTimes(decoder(net).head)
        if sum(p.numel() for p in head.parameters())!=12352 or any(p.requires_grad for p in net.parameters()):
            raise ValueError('Wrong trainable set')
        device = 'cuda' if torch.cuda.mem_get_info()[0]>7*1024**3 else 'cpu'
        cache = extract(net,val,'val',device)
        zero,check = evaluate(head,cache,True)
        check.update(audit(zero,cache['original']))
        print('zero',check,flush=True)
        write_json(dest/'zero.json',check)
        tr = extract(net,train,'train',device)
        write_json(dest/'train.json',tr['summary'])
        best = fit(head,tr,cache,dest,ckpt,protocol,smoke)
        del tr
        if any(p.grad is not None for p in net.parameters()):
            raise ValueError('Frozen path accumulated gradients')
        names = ['protocol.json','zero.json','train.json','metrics.csv','runtime.json']
        write_json(dest/'timing.json',timing(net,head,val))
        names.append('timing.json')
        if smoke:
            mark_done(dest,names)
            return
        lock_selection(dest/'TEST_LOCK.json',dict(source=protocol['sha256'],T2=best,precision='FP32'))
        stats = compare(head,cache,'val',dest)
        if abs(stats['all']['S1']-best['dice'])>1e-9:
            raise ValueError('VAL replay mismatch')
        original = (read(JOINT/'result'/JS/'joint_stream/val.json')['metrics']['dice_mean']
                    if protocol['source']=='JS1' else read(SEG/'result'/S1/'natural/val.json')['stats']['all']['S0'])
        if abs(original-stats['all']['S0'])>1e-5:
            raise ValueError('Old VAL metrics do not match')
        lock_selection(dest/'decision.json',dict(split='val',candidate=accepted(stats)))
        panel(net,head,val,dest)
        del cache
        gc.collect()
        test = build_manifest(Path(m['root']),seed=cfg['seed'],recent_frames=64,local_frames=16,
                              max_prefix=0,splits=('test',),minimum_frames=1)
        if (test['manifest_sha256']!=read(SEG/'result'/S1/'natural/test.json')['manifest_sha256']
            or {c['patient'] for c in test['test']}&{c['patient'] for k in ('train','val') for c in m[k]}):
            raise ValueError('Unexpected TEST sources')
        heldout = extract(net,data_for(test,'test',cfg,False),'test',device)
        compare(head,heldout,'test',dest)
        mark_done(dest,names+['TEST_LOCK.json','val_frames.csv','val.json','test.json','decision.json',
                              'val_panel.csv','panel.json'])


if __name__=='__main__':
    main()
