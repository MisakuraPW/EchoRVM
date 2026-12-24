"""Frozen representation screen: A-R400, E0 and EC. No transferred task heads."""
import argparse
import copy
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from models.ef_readout import TemporalEFReadout
from models.final_temporal_mae import load_final_model
from research_pipeline import ar_joint_stream as js
from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json,digest
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_ec as ec,run_ar_joint_stream as joint
from tools.run_ar_jg import signature
from tools.run_patch8_stage_a import read,lock_selection
from tools.ar_rolling_stats import paired
from utils.checkpoint import atomic_torch_save

ARMS = ('AR400','E0','EC')


def develop(smoke):
    # Use just the two development manifests, not the joint model or its weights.
    data = read(joint.OLD/'result/ar_joint_20261206/joint_ft/request.json')['config']['data']
    em = js._load_manifest(data['ef_recipe']['data']['manifest'])
    sm = js._load_manifest(data['seg_recipe']['data']['coverage_manifest'])
    if 'test' in sm or 'test' in em:
        raise ValueError('Unexpected split in development inventory')
    tr,va = [js.Union(sm,em,split,data['seed'],data['seg_recipe']['data']['augmentation'],
                      limit=32 if smoke else None) for split in ('train','val')]
    tr.aug = None
    if set(r[0] for r in tr.records).intersection(r[0] for r in va.records):
        raise ValueError('Patient overlap')
    if not smoke:
        for ds,pop in ((tr,(7427,7460,14920)),(va,(1279,1288,2576))):
            if tuple(ds.stats()[k] for k in ('ef','seg','targets'))!=pop:
                raise ValueError('Missing patients')
    return dict(data=data),SimpleNamespace(train=tr,val=va)


def sources(tag,smoke):
    cfg = ec.plan(tag,smoke)
    ec.verify(cfg)
    result = {'AR400':ec.SOURCE}
    for arm in ARMS[1:]:
        d = ec.layout(cfg,arm)
        src = d['ckpt']/'final.pt'
        if read(d['result']/'summary.json')['checkpoints']['final.pt']['sha256']!=file_hash(src):
            raise ValueError('SSL signature mismatch')
        result[arm] = src
    return result


def init(task,device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        if task=='ef':
            head = TemporalEFReadout(384)
            head.history_type.requires_grad_(False)
            nn.init.zeros_(head.regress[-1].weight)
            nn.init.constant_(head.regress[-1].bias,.5)
        else:
            head = nn.Linear(384,128)
    return head.to(device)


def native(_,desc,ids):
    if not torch.equal(desc[:,::2],desc[:,1::2]):
        raise ValueError('Nonrepeat descriptors')
    return desc[:,::2]


@torch.no_grad()
def extract(model,data,device,batch_size=12,workers=2):
    # A full W64 is retained once; later arrivals only append the new eight tubelets.
    size = data.stats()
    ef = torch.zeros(size['ef'],64,384,device=device)
    seg = torch.empty(size['seg'],2,196,384,device=device)
    truth = torch.empty(size['seg'],2,112,112,dtype=torch.bool,device=device)
    ids,labels,counts,frames,seg_ids = [],[],[],[],[]
    tap = SimpleNamespace(backbone=model,parameters=model.parameters,ef=None,seg=lambda z,grid:z)
    start = time.perf_counter()
    loader = torch.utils.data.DataLoader(data,batch_size=batch_size,collate_fn=list,num_workers=workers,
                                         prefetch_factor=1 if workers else None)
    for i,samples in enumerate(loader):
        seq,planes = js.forward(tap,samples,ef_reader=native)
        k = 0
        for s,series in zip(samples,seq,strict=True):
            if s['ef'] is not None:
                n = min(5,s['nframes']//16-3)
                if n<1 or series.shape!=(n,32,384) or not torch.equal(series[1:,:24],series[:-1,8:]):
                    raise ValueError('Missing real arrivals or overlapping FIFO mismatch')
                ef[len(ids),:24+n*8] = torch.cat([series[0],series[1:,-8:].reshape(-1,384)])
                ids.append(joint.opaque(s['patient']))
                labels.append(s['ef'])
                counts.append(n)
            if s['targets']:
                if len(s['targets'])!=2 or max(s['targets'])>=s['nframes']:
                    raise ValueError('Incomplete pair')
                seg[len(seg_ids)] = planes[k:k+2]
                truth[len(seg_ids)] = s['mask'].bool()
                frames.append(s['targets'])
                seg_ids.append(joint.opaque(s['patient']))
                k += 2
        if i%40==0 or i+1==len(loader):
            print('features',i+1,len(loader),'elapsed',round(time.perf_counter()-start,2),flush=True)
    if (len(ids),len(seg_ids))!=(size['ef'],size['seg']) or not torch.isfinite(ef).all() or not torch.isfinite(seg).all():
        raise ValueError('Cache mismatch')
    if len(set(ids))!=len(ids) or len(set(seg_ids))!=len(seg_ids):
        raise ValueError('Duplicate patient')
    return dict(ef=dict(x=ef,ids=ids,y=torch.tensor(labels,device=device),n=torch.tensor(counts,device=device)),
                seg=dict(x=seg,ids=seg_ids,y=truth,frames=frames))


def outputs(head,cache,task,idx):
    x = cache['x'][idx]
    if task=='ef':
        # Finished rows have no more EF calls; never submit zero-filled cache slack.
        valid = torch.arange(5,device=x.device)[None,:]<cache['n'][idx,None]
        rows,t = valid.nonzero(as_tuple=True)
        windows = x[rows[:,None],8*t[:,None]+torch.arange(32,device=x.device)]
        y = head(windows.repeat_interleave(2,1),0)*100.
        return x.new_zeros(valid.shape).index_put((rows,t),y)
    return head(x).reshape(len(x),2,14,14,8,8,2).permute(0,1,6,2,4,3,5).reshape(len(x),2,2,112,112)


def loss(head,cache,task,idx):
    y = outputs(head,cache,task,idx)
    target = cache['y'][idx]
    if task=='ef':
        n = cache['n'][idx]
        valid = torch.arange(5,device=n.device)[None,:]<n[:,None]
        return (((y-target[:,None]).abs()*valid).sum(1)/n).mean()
    ref = torch.stack([~target,target],2).float()
    p = y.softmax(2)
    return (1-(2*(ref*p).sum((-2,-1))+1e-5)/((ref+p).sum((-2,-1))+1e-5)).mean()


@torch.no_grad()
def evaluate(head,cache,task):
    head.eval()
    values = []
    for idx in torch.arange(len(cache['x']),device=cache['x'].device).split(64):
        pred = outputs(head,cache,task,idx)
        if task=='seg':
            y = cache['y'][idx]
            mask = pred.argmax(2).bool()
            pred = torch.stack([v.sum((-2,-1)) for v in (mask&y,mask,y)],-1)
        values.append(pred.cpu())
    raw = torch.cat(values).numpy()
    rows = []
    if task=='ef':
        truth = cache['y'].cpu().numpy()
        counts = cache['n'].cpu().numpy()
        err = raw-truth[:,None]
        ok = counts==5
        for i,case in enumerate(cache['ids']):
            rows.append(dict(case=case,n=int(counts[i]),target=float(truth[i]),
                     **{str(64+t*16):float(raw[i,t]) for t in range(counts[i])}))
        q = abs(err[ok])
        metric = dict(n=len(raw),n128=int(ok.sum()),M=float(q[:,1:].mean()),
                      first=float(abs(err[:,0]).mean()),last128=float(q[:,-1].mean()),
                      mean5=float(abs(err[ok].mean(1)).mean()),
                      last_available_cap128=float(abs(err[np.arange(len(err)),counts-1]).mean()))
        return metric,rows,{k:float(v) for k,v in zip(np.array(cache['ids'])[ok],q[:,1:].mean(1))}
    tp,p,t = raw.transpose(2,0,1)
    dice = 200*tp/np.maximum(1,p+t)
    for i,case in enumerate(cache['ids']):
        for j,f in enumerate(cache['frames'][i]):
            rows.append(dict(case=case,f=f,tp=int(tp[i,j]),p=int(p[i,j]),t=int(t[i,j]),dice_pp=dice[i,j]))
    metric = dict(n=len(raw),frames=2*len(raw),D=float(dice.mean()),global_dice=200*float(tp.sum()/(p+t).sum()))
    return metric,rows,dict(zip(cache['ids'],dice.mean(1)))


def fit(tr,va,task,out,ckpt,protocol):
    head = init(task,tr['x'].device)
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
    save = ckpt/(task+'_last.pt')
    best,history,bad = None,[],0
    if save.exists():
        saved = torch.load(save,map_location=tr['x'].device,weights_only=False)
        if saved['protocol']!=protocol:
            raise ValueError('Incompatible recovery')
        head.load_state_dict(saved['head'])
        opt.load_state_dict(saved['opt'])
        best,history,bad = saved['best'],saved['history'],saved['bad']
    for epoch in range(len(history)+1,(1 if protocol['smoke'] else 30)+1):
        if bad>=6:
            break
        start = time.perf_counter()
        head.train()
        order = torch.randperm(len(tr['x']),generator=torch.Generator().manual_seed(42+epoch)).to(tr['x'].device)
        total = 0.
        for idx in order.split(64):
            opt.zero_grad(set_to_none=True)
            obj = loss(head,tr,task,idx)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += float(obj.detach())*len(idx)
        stats,_,_ = evaluate(head,va,task)
        score = stats['M'] if task=='ef' else -stats['D']
        history.append(dict(epoch=epoch,loss=total/len(order),seconds=time.perf_counter()-start,**stats))
        print(task,history[-1],flush=True)
        if best is None or score<best['score']:
            best = dict(epoch=epoch,score=score,head=copy.deepcopy(head.state_dict()))
            bad = 0
        else:
            bad += 1
        atomic_torch_save(dict(protocol=protocol,head=head.state_dict(),opt=opt.state_dict(),
                          best=best,history=history,bad=bad),save)
    csv_rows(out/(task+'.csv'),history)
    path = ckpt/(task+'.pt')
    if not path.exists():
        atomic_torch_save(best,path)
    head.load_state_dict(torch.load(path,map_location=tr['x'].device,weights_only=False)['head'])
    if any(not torch.equal(v,best['head'][k]) for k,v in head.state_dict().items()):
        raise ValueError('Probe checkpoint mismatch')
    return dict(epoch=best['epoch'],sha256=file_hash(path),epochs=len(history))


def frozen(path):
    net,_,info = load_final_model(path)
    if info['initialized_keys'] or info['discarded_keys'] or net.forward_variant!='mid_read' or net.read_after_block!=6:
        raise ValueError('Not exact A-R encoder')
    return net.cuda().eval().requires_grad_(False)


def score(cache,ckpt,locks,dest,split):
    report,pairs = {},{}
    for task in ('ef','seg'):
        path = ckpt/(task+'.pt')
        if file_hash(path)!=locks[task]['sha256']:
            raise ValueError('Probe changed')
        head = init(task,'cuda')
        head.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['head'])
        report[task],rows,pairs[task] = evaluate(head,cache[task],task)
        if split=='val':
            csv_rows(dest/('val_'+task+'.csv'),rows)
    write_json(dest/(split+'.json'),report)
    print(split,report,flush=True)
    return pairs


def compare(results,contrasts=None):
    output = {}
    for name,base in contrasts or [('EC','E0'),('EC','AR400'),('E0','AR400')]:
        item = {}
        for task in ('ef','seg'):
            a,b = results[name][task],results[base][task]
            if a.keys()!=b.keys():
                raise ValueError('Unpaired cohort')
            item[task] = paired(np.array(list(a.values())),np.array([b[i] for i in a]))[0].tolist()
        output[name+'-'+base] = item
    return output


def passes(d):
    m,dice = d['ef'][2],d['seg'][2]
    return (m<=-.05 and dice>=-.10) or (dice>=.10 and m<=.05)


def reference_pairs(directory):
    import csv
    def records(task):
        with (directory/('val_'+task+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    ef = {r['case']:float(np.mean([abs(float(r[str(t)])-float(r['target'])) for t in (80,96,112,128)]))
          for r in records('ef') if int(r['n'])==5}
    seg = {}
    for r in records('seg'):
        seg.setdefault(r['case'],[]).append(float(r['dice_pp']))
    if not all(len(v)==2 for v in seg.values()):
        raise ValueError('Incomplete reference tracings')
    return dict(ef=ef,seg={k:float(np.mean(v)) for k,v in seg.items()})


def run(tag,smoke,*,rolling_sources=None,reference=None,include_ec=False,rolling_reference=None):
    if rolling_reference is not None and (reference is None or not verify_done(rolling_reference)):
        raise ValueError('Additional RS reference requires sealed reference results')
    paths = sources(tag,smoke) if rolling_sources is None else rolling_sources
    contrasts = None if rolling_sources is None else [('RS','RR')]
    if reference is not None:
        if not verify_done(reference) or len(paths)!=1:
            raise ValueError('One new probe and sealed archived controls required')
        candidate = next(iter(paths))
        bases = ('E0','AR400','EC') if include_ec else ('E0','AR400')
        refs = {k:reference for k in bases}
        if rolling_reference is not None:
            bases = (*bases,'RS')
            refs['RS'] = rolling_reference
        contrasts = [(candidate,base) for base in bases]
    cfg,data = develop(smoke)
    name = safe_name(tag)+('_smoke' if smoke else '')
    root = ec.ROOT/'result'/name/'probes'
    save = ec.ROOT/'ckpt'/name/'probes'
    with run_lock(root):
        if verify_done(root):
            return
        common = dict(smoke=smoke,seed=42,code=file_hash(__file__),
                      datasets={s:digest(getattr(data,s).records) for s in ('train','val')},
                      init={t:signature(init(t,'cpu')) for t in ('ef','seg')},
                      recipe='natural frozen FP32; one unaugmented view; EF C0 FIFO L1 pp through 128, patch linear soft Dice pp; AdamW .001 wd .01 clip1 batch64 epochs30 patience6')
        locks,pairs = {},{}
        if reference is not None:
            common['reference_seal'] = file_hash(reference/'DONE.json')
            if rolling_reference is not None:
                common['rs_seal'] = file_hash(rolling_reference/'DONE.json')
            for _,base in contrasts:
                prior = read(refs[base]/base/'protocol.json')
                if any(common[k]!=prior[k] for k in ('datasets','init','seed','recipe','smoke')):
                    raise ValueError('Unmatched probe data or initialization')
                pairs[base] = reference_pairs(refs[base]/base)
        files = []
        for arm,path in paths.items():
            out,ckpt = root/arm,save/arm
            p = dict(common,source=file_hash(path))
            lock_selection(out/'protocol.json',p)
            model = frozen(path)
            before = signature(model)
            if not (out/'lock.json').exists():
                tr = extract(model,data.train,'cuda')
                va = extract(model,data.val,'cuda')
                locks[arm] = {t:fit(tr[t],va[t],t,out,ckpt,p) for t in ('ef','seg')}
                del tr
                lock_selection(out/'lock.json',locks[arm])
            else:
                locks[arm] = read(out/'lock.json')
                va = extract(model,data.val,'cuda')
            pairs[arm] = score(va,ckpt,locks[arm],out,'val')
            if signature(model)!=before:
                raise ValueError('Frozen model changed')
            del va,model
            files.extend(arm+'/'+item for item in ['val.json','val_ef.csv','val_seg.csv','ef.csv','seg.csv','protocol.json','lock.json'])
        dev = compare(pairs,contrasts)
        if reference is not None:
            decision = dict(contrasts=dev, **{'meets_'+base:passes(dev[candidate+'-'+base]) for base in bases})
        elif rolling_sources is None:
            decision = dict(contrasts=dev,meets_E0=passes(dev['EC-E0']),meets_AR400=passes(dev['EC-AR400']))
        else:
            decision = dict(contrasts=dev,meets_RR=passes(dev['RS-RR']))
        lock_selection(root/'decision.json',decision)
        files.append('decision.json')
        if not smoke:
            lock_selection(root/'TEST_LOCK.json',dict(weights=locks,protocol=common))
            test = joint.heldout(cfg,data)
            for arm,path in paths.items():
                if file_hash(path)!=read(root/arm/'protocol.json')['source']:
                    raise ValueError('SSL source changed')
                cache = extract(frozen(path),test,'cuda')
                pairs[arm] = score(cache,save/arm,locks[arm],root/arm,'test')
                del cache
                files.append(arm+'/test.json')
            if reference is None:
                write_json(root/'test_pairs.json',compare(pairs,contrasts))
                files.append('test_pairs.json')
            else:
                write_json(root/'test_reference.json',{base:read(refs[base]/base/'test.json') for _,base in contrasts})
                files.append('test_reference.json')
            files.append('TEST_LOCK.json')
        mark_done(root,files)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['smoke','run'])
    parser.add_argument('--tag',required=True)
    args = parser.parse_args()
    run(args.tag,args.action=='smoke')
