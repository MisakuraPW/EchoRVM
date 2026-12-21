"""T10: extend T6's spatial augmentation only to the two augmented decoder views."""
import argparse
import gc
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_t1, ar_t6, ar_joint_stream as js
from research_pipeline.artifacts import file_hash, run_lock, mark_done, verify_done, write_json
from research_pipeline.config import safe_name
from research_pipeline.engine import csv_rows
from tools import run_ar_t6 as refit, run_ar_tseg as seg, run_ar_jod as jod
from tools.run_ar_t5 import room
from tools.run_patch8_stage_a import read, lock_selection
from utils.checkpoint import atomic_torch_save
from utils.final_temporal_data import _rng

ROOT = refit.ROOT.with_name('outputs_ar_t10')
TAG = 'ar_t6_20261221'
BASE = refit.ROOT/'result'/TAG
CKPT = refit.ROOT/'ckpt'/TAG
SEAL = 'bee60ffa98b95f524faf5f835c9cb0f4b8986de42fbdf5c50b751309364e7e22'
COMMON = ['protocol.json','features.json','JOD/metrics.csv','JOD/runtime.json','JF/metrics.csv',
          'JF/runtime.json','mirror.json','val.json','fitted.json']
FORMAL = COMMON+['training.png','timing.json','decision.json','TEST_LOCK.json','test.json',
                 'val_seg.csv','val_ef.csv']


def translate(sample,view):
    if view not in (1,2):
        raise ValueError('Only augmented TRAIN views may move')
    rng = _rng(42,'T10-spatial',sample['patient'],view)
    ij,signs = rng.integers(8,size=2),rng.integers(2,size=2)
    return ar_t6.augment(sample,tuple(ar_t6.residue(int(i),bool(s)) for i,s in zip(ij,signs)))


class Views(refit.jd.TrainViews):
    def __getitem__(self,index):
        sample = super().__getitem__(index)
        return translate(sample,self.view) if self.view else sample


def plan(tag,smoke):
    cfg,_ = refit.jo.plan(tag,smoke)
    if file_hash(BASE/'DONE.json')!=SEAL or not verify_done(BASE):
        raise ValueError('Invalid T6 seal')
    lock = read(BASE/'TEST_LOCK.json')
    fitted = lock['fitted']
    if (not read(BASE/'decision.json')['candidate'] or lock['decision']!=file_hash(BASE/'decision.json')
            or read(BASE/'JO2.json')['pair']!=[7,8] or fitted['JO2']!=file_hash(CKPT/'mean.pt')
            or lock['T6']!=file_hash(CKPT/'T6.pt') or fitted['JA']['sha256']!=file_hash(CKPT/'JA.pt')):
        raise ValueError('Expected accepted T6 with matching mean and JA')
    p = dict(tag=cfg['run']['tag'],smoke=smoke,source=lock['T6'],seal=SEAL,mean=fitted['JO2'],JA=fitted['JA'],
             code=[file_hash(f) for f in (__file__,ar_t6.__file__,refit.__file__,refit.decoder.__file__,
                                          refit.jf.__file__,refit.jd.__file__,ar_t1.__file__,seg.__file__)],
             train='Original T6 7+8 mean decoder. Fixed spatial residue on TRAIN A4 views 1 and 2 only. '
                   'Independent seeds per view; retain whole foreground or revert. T6 JA fixed.',
             gate='VAL patient +.03pp vs T6, global/ED/ES >=-.02pp and EF exact. JR descriptive only.')
    return cfg,p


def load(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def fit(exp,initial,cfg,p,dest,ckpt):
    net = exp.model
    data = cfg['data']['seg_recipe']['data']
    manifest = refit.jf._load_manifest(data['coverage_manifest'])
    if 'test' in manifest:
        raise ValueError('No TEST data during fitting')
    limit = 64 if p['smoke'] else None
    natural = refit.jf.NaturalVideos(manifest,'val',42,limit=limit)
    views = [Views(manifest,data['augmentation'],j,limit) for j in range(3)]
    if not p['smoke'] and room()<30*2**30:
        raise MemoryError('Need 30 GiB available host memory')
    validation,gray_val,_,vi = refit.collect(net,[natural],[],128,'VAL')
    cache,gray,_,ti = refit.collect(net,views,[],192,'TRAIN')
    if not p['smoke']:
        original = read(BASE/'features.json')
        for new,prior in zip(ti['views'],original['train']['views'],strict=True):
            if any(new[k]!=prior[k] for k in ('cases','targets','shifted')):
                raise ValueError('Changed supervision or temporal crop')
        if (vi['views']!=original['val']['views'] or 'spatial_applied' in ti['views'][0]
                or any(v['spatial_applied']<=0 or min(v['spatial_hist_yx'])<=0 for v in ti['views'][1:])):
            raise ValueError('Unexpected spatial coverage')
    frozen = refit.jd.signature(net)
    protocol = dict(p,frozen=frozen,initial=refit.je.signature(initial))
    if protocol['initial']!=read(BASE/'features.json')['initial_jf']:
        raise ValueError('Initial refiner drift')
    write_json(dest/'features.json',dict(train=ti,val=vi,initial_jf=protocol['initial'],frozen=frozen))
    chosen = refit.decoder.fit(net,cache,validation,dest/'JOD',ckpt/'JOD',protocol,parent_hash=p['mean'])
    net.eval().requires_grad_(False)
    if refit.jd.signature(net)!=frozen:
        raise ValueError('Frozen encoder/JA moved')
    tr = refit.coarse(net,cache,gray)
    va = refit.coarse(net,validation,gray_val)
    del gray,gray_val,cache,validation
    gc.collect()
    if abs(refit.jf.jf.validate(initial.cuda(),va,check=True)['dice']-chosen['dice'])>1e-5:
        raise ValueError('Zero refiner drift')
    refined = refit.jf.fit(initial,tr,va,dict(protocol,sha256=chosen['sha256']),dest/'JF',ckpt/'JF')
    fitted = dict(T6_mean=p['mean'],JOD=chosen,JF=refined,T6_JA=p['JA'])
    lock_selection(dest/'fitted.json',fitted)
    return fitted


def bundle(exp,base,p,ckpt,fitted):
    if fitted['T6_mean']!=p['mean'] or fitted['T6_JA']!=p['JA']:
        raise ValueError('Wrong T6 source')
    net = exp.model
    refiner = refit.jf.jf.Refiner().cuda()
    for name,parent,head in [('JOD',p['mean'],net),('JF',fitted['JOD']['sha256'],refiner)]:
        path = ckpt/name/'best.pt'
        if file_hash(path)!=fitted[name]['sha256']:
            raise ValueError('Wrong head checkpoint')
        payload = load(path)
        if payload['source']!=parent or payload['epoch']!=fitted[name]['epoch']:
            raise ValueError('Wrong head source')
        head.load_state_dict(payload['model'],strict=True)
    net.refiner = refiner
    refit.live.prune(net.backbone)
    net.eval().requires_grad_(False)
    net.ef.full_mass = True
    if refit.jd.signature(net)!=refit.jd.signature(base):
        raise ValueError('T6 encoder/JA mismatch')
    path = ckpt/'T10.pt'
    if not path.exists():
        package = torch.load(CKPT/'T6.pt',map_location='cpu',weights_only=True)
        package.update(model=net.state_dict(),sources=fitted)
        atomic_torch_save(package,path)
    new = refit.live.load(path,'cuda')
    if not new.ef.full_mass or refit.je.signature(net)!=refit.je.signature(new):
        raise ValueError('Bundle reload drift')
    return new,file_hash(path)


def names(x):
    if isinstance(x,dict):
        return {k.replace('JR','T6').replace('JAlign','T10'):names(v) for k,v in x.items()}
    if isinstance(x,list):
        return [names(v) for v in x]
    return {'JR':'T6','JAlign':'T10'}.get(x,x) if isinstance(x,str) else x


@torch.no_grad()
def paired(base,new,batch):
    def encode(live,x,_):
        out = base.backbone.stream_clip(x,live.state)
        live.state = out['final_state']
        tokens = out['features'].flatten(0,1)
        hard = [m.refiner.dense(x,m.seg(tokens,14)).reshape(len(x),16,112,112)>0 for m in (base,new)]
        desc = out['frame_outputs'][:,::2].mean(2)
        return torch.stack(hard,2),dict(JR=desc,T10=desc)
    values,z = ar_t1.shared_batch(base,{'T10':new.ef},batch,encode_heads=encode)
    for a,b in zip(values['JR'],values['T10'],strict=True):
        if (a is None)!=(b is None) or (a is not None and not torch.equal(a,b)):
            raise ValueError('T6 EF read changed')
    return [js.rows_for(batch,values[key],None if z is None else z[:,:,i])
            for i,key in enumerate(('JR','T10'))]


def check_val(ef,frames):
    prior = {(r['case'],int(r['end'])):r for r in refit.jm.table(BASE/'val_ef.csv')}
    for r in ef:
        old = prior.pop((r['case'],r['end']))
        if (r['nframes']!=int(old['nframes']) or float(old['target'])!=r['target']
                or float(old['T6'])!=r['T6'] or r['T6']!=r['T10']):
            raise ValueError('T6 archived EF drift')
    masks = {(r['case'],int(r['f'])):r for r in refit.jm.table(BASE/'val_seg.csv') if r['model']=='T6'}
    for r in frames:
        old = masks.pop((r['case'],int(r['f'])))
        if (any(int(old[k])!=int(r[field]) for k,field in [('p','T6_p'),('tp','T6_tp'),('t','t')])
                or old['phase']!=r['phase']):
            raise ValueError('T6 mask replay drift')
    if prior or masks or len(ef)!=9839 or len(frames)!=2576:
        raise ValueError('Incomplete T6 replay')


def decision(seg_stats,exact):
    overall = seg_stats['all']
    ok = (exact and overall['delta_pp']>=.03 and overall['global_delta_pp']>=-.02
          and min(seg_stats[k]['delta_pp'] for k in ('ED','ES'))>=-.02)
    return dict(split='val',reference='T6',candidate=bool(ok))


@torch.no_grad()
def evaluate(base,new,data,anchor,dest,split,smoke,fitted):
    if split not in ('val','test') or (split=='test' and (smoke or not (dest/'decision.json').exists()
            or read(dest/'TEST_LOCK.json')['fitted']!=fitted)):
        raise ValueError('No formal lock')
    rows = dict(JR=[],JAlign=[])
    start = time.perf_counter()
    table = []
    for i in range(0,len(data),8):
        samples = [data[j] for j in range(i,min(i+8,len(data)))]
        left,right = paired(base,new,samples)
        rows['JR'].extend(left)
        rows['JAlign'].extend(right)
        if split=='val':
            lengths = {s['patient']:s['nframes'] for s in samples}
            for r in left:
                if r['view']=='ef':
                    table.extend(dict(case=refit.jm.opaque(r['patient']),end=64+16*j,nframes=lengths[r['patient']],
                                      target=r['target'],T6=y,T10=y) for j,y in enumerate(r['readings']))
        if i%128==0 or i+8>=len(data):
            print(split,i+len(samples),len(data),round(time.perf_counter()-start,1),flush=True)
    # Use common patient-paired metrics but audit against T6's archive, not the original JR files.
    out = names(refit.report.summarize(rows,data,anchor,dest,split,True))
    out['ef_check'] = jod.identical(rows['JR'],rows['JAlign'])
    frames,stats,geo = names(list(seg.analyze(rows['JR'],rows['JAlign'],'T10')))
    out.update(seg=stats,geometry=geo,seconds=time.perf_counter()-start)
    if not smoke:
        prior = read(BASE/(split+'.json'))
        if (out['coverage']!=prior['coverage'] or any(out['metrics']['T6'][k]!=prior['metrics']['T6'][k]
                for k in ('instant','dice_mean','dice_global_mean','mae_pp'))):
            raise ValueError('Parent replay mismatch')
        out['JR_reference'] = prior['metrics']['JR']
        if split=='val':
            check_val(table,frames)
            if abs(out['metrics']['T10']['dice_mean']-fitted['JF']['dice'])>1e-5:
                raise ValueError('Training cache vs dense drift')
            csv_rows(dest/'val_ef.csv',table)
            csv_rows(dest/'val_seg.csv',frames)
            lock_selection(dest/'decision.json',decision(stats,out['ef_check']['bitwise_equal']))
    write_json(dest/(split+'.json'),out)


def plot(dest,fitted):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,key in zip(axes,('JOD','JF')):
        rows = refit.jm.table(dest/key/'metrics.csv')
        ax.plot([int(r['epoch']) for r in rows],[100*float(r['dice']) for r in rows],marker='.')
        ax.axvline(fitted[key]['epoch'],color='#ad4924',ls=':')
        ax.set(title=key+' (T10)',xlabel='Epoch',ylabel='VAL patient Dice (%)')
    fig.savefig(dest/'training.png',dpi=160)
    plt.close(fig)


def run(cfg,p,dest,ckpt):
    smoke = p['smoke']
    lock_selection(dest/'protocol.json',p)
    if shutil.disk_usage(ROOT).free<10*2**30:
        raise OSError('Need 10 GiB free')
    torch.manual_seed(42)
    exp = refit.jo.parent.experiment(cfg)
    torch.set_num_threads(2)
    initial = refit.jf.jf.Refiner()
    base = refit.live.load(CKPT/'T6.pt','cuda')
    exp.model.load_state_dict(load(CKPT/'mean.pt')['model'],strict=True)
    exp.model.ef.load_state_dict(load(CKPT/'JA.pt')['head'],strict=True)
    exp.model.eval().requires_grad_(False)
    if (not base.ef.full_mass or not refit.cycle.tensors_equal(base.ef.state_dict(),exp.model.ef.state_dict())
            or any(not torch.equal(t,exp.model.backbone.state_dict()[k]) for k,t in base.backbone.state_dict().items())):
        raise ValueError('T6 frozen path mismatch')
    if (dest/'fitted.json').exists():
        fitted = read(dest/'fitted.json')
    else:
        fitted = fit(exp,initial,cfg,p,dest,ckpt)
        gc.collect()
        torch.cuda.empty_cache()
    net,sha = bundle(exp,base,p,ckpt,fitted)
    case = next(c for c in refit.jf._load_manifest(cfg['data']['ef_recipe']['data']['manifest'])['train']
                if c['frames']>=256)
    x = refit.jm.frames(case,0,256)[None].cuda()
    write_json(dest/'mirror.json',refit.report.jr.mirror(net,exp.model,x))
    if not smoke:
        plot(dest,fitted)
        if not (dest/'timing.json').exists():
            write_json(dest/'timing.json',names(refit.report.timing(dict(JR=base,JAlign=net),x)))
    anchor = cfg['stages'][0]['anchor']
    if not (dest/'val.json').exists():
        evaluate(base,net,exp.val,anchor,dest,'val',smoke,fitted)
    if not smoke:
        lock_selection(dest/'TEST_LOCK.json',dict(T10=sha,T6=p['source'],fitted=fitted,
                                                 decision=file_hash(dest/'decision.json')))
        if not (dest/'test.json').exists():
            evaluate(base,net,refit.jo.parent.heldout(cfg,exp),anchor,dest,'test',False,fitted)
    mark_done(dest,COMMON if smoke else FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=safe_name)
    args = parser.parse_args()
    cfg,p = plan(args.tag,args.action=='smoke')
    if args.action=='plan':
        print(p)
        return
    dest,ckpt = ROOT/'result'/p['tag'],ROOT/'ckpt'/p['tag']
    ckpt.mkdir(parents=True,exist_ok=True)
    with run_lock(dest):
        if not verify_done(dest):
            run(cfg,p,dest,ckpt)
        elif read(dest/'protocol.json')!=p:
            raise ValueError('Different sealed study')
        if not p['smoke']:
            refit.archive(dest,FORMAL)


if __name__=='__main__':
    main()
