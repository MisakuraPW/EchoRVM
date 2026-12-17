"""JA: train exactly one C0 with full-mass, single-count retirement."""
import argparse
import copy
import csv
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline.artifacts import file_hash,mark_done,run_lock,verify_done,write_json
from research_pipeline.config import safe_name
from tools import run_ar_je as base, run_ar_jf as jf
from tools.run_ar_jg import replay
from tools.run_patch8_stage_a import read,lock_selection
from utils.augmentation import build_echo_augment_config
from utils.final_temporal_data import _load_manifest,build_manifest

ROOT = base.parent.FS/'outputs_ar_ja'
JE = jf.jx.jp.JE
JF = jf.ROOT/'result/ar_jf_20261217'


def plan(tag,smoke):
    cfg,templates,p,folder,path = base.plan(tag,smoke)
    if not verify_done(JE) or not verify_done(JF):
        raise ValueError('Earlier results are not sealed')
    prior = read(JE/'protocol.json')
    locks = read(JE/'TEST_LOCK.json')
    if (p['source']!='JOD' or p['sha256']!=locks['parent'] or
            any(p[k]!=prior[k] for k in ['source','sha256','training','select','lengths'])):
        raise ValueError('Changed JE recipe')
    p.update(code=[file_hash(k) for k in (__file__,base.__file__,base.je.__file__)],
             JA='Same retiring slot as JE but without log-count adjustment; entire mass retained',
             gate='JA vs JE: M<=+.01; 128 lower; 144-192 improves >=.03 and beats running parent; first/high<=+.05 low<=+.10; faster than dual',
             reference=locks,reference_seal=file_hash(JE/'DONE.json'))
    p.pop('strong')
    return cfg,templates,p,folder,path


def reference(net,arm,protocol):
    stamp = protocol['reference'][arm]
    path = base.ROOT/'ckpt'/JE.name/(arm+'.pt')
    if file_hash(path)!=stamp['sha256']:
        raise ValueError('Changed reference head')
    payload = torch.load(path,map_location='cpu',weights_only=False)
    if payload['source']!=protocol['sha256'] or payload['epoch']!=stamp['epoch'] or payload['arm']!=arm:
        raise ValueError('Incorrect comparison checkpoint')
    head = copy.deepcopy(net.ef)
    head.load_state_dict(payload['head'],strict=True)
    return head.eval().requires_grad_(False)


def compare_rows(new,old):
    def load(path):
        d = {}
        with path.open(encoding='utf-8-sig') as file:
            for r in csv.DictReader(file):
                key = r['case'],int(r['end'])
                if key in d:
                    raise ValueError('Duplicate read')
                d[key] = tuple(float(r[k]) for k in ('target','nframes',*base.SYSTEMS))
        return d
    a,b = load(new),load(old)
    if not a or a.keys()!=b.keys():
        raise ValueError('Different paired population')
    delta = np.array([a[k] for k in a])-np.array([b[k] for k in a])
    if np.any(delta[:,:2]!=0) or not np.isfinite(delta).all() or np.max(np.abs(delta))>.001:
        raise ValueError('Different label, duration or reference prediction')
    return dict(readings=len(a),cases=len({k[0] for k in a}),max_difference_pp=float(np.max(abs(delta))))


def gate(stats,fast):
    group = stats['128']
    def d(key,metric):
        v = group[key][metric]
        return v['JA']-v['JE']
    if not stats['192']:
        return False
    late = stats['192']['all']['late']
    return bool(fast and d('all','M')<=.01 and d('all','mae128')<0
                and late['JA']<=late['JE']-.03 and late['JA']<late['cumulative']
                and d('all','mae64')<=.05 and d('under50','M')<=.10 and d('50plus','M')<=.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','smoke','run'))
    parser.add_argument('--tag',type=safe_name,required=True)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,templates,protocol,folder,path = plan(args.tag,smoke)
    print(protocol,flush=True)
    if args.action=='plan':
        return
    tag = args.tag+('_smoke' if smoke else '')
    dest,ckpt = ROOT/'result'/tag,ROOT/'ckpt'/tag
    with run_lock(dest):
        if verify_done(dest):
            return
        ckpt.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        manifest_path = cfg['data']['ef_recipe']['data']['manifest']
        manifest = _load_manifest(manifest_path)
        tr,va = [manifest[k][:(32 if smoke else None)] for k in ('train','val')]
        dev = {c['patient'] for c in tr+va}
        if 'test' in manifest or len(dev)!=len(tr)+len(va) or (not smoke and (len(tr),len(va))!=(7427,1279)):
            raise ValueError('Incorrect development population')
        aug,per_frame,preset = build_echo_augment_config(cfg['data']['seg_recipe']['data']['augmentation'],112)
        net = base.parent.experiment(cfg).model.cuda()
        base.jod.jo.load_net(net,path)
        net.requires_grad_(False)
        protocol.update(frozen=base.signature(net),manifest=file_hash(manifest_path),augmentation=preset)
        prior = read(JE/'protocol.json')
        if per_frame or any(protocol[k]!=prior[k] for k in ('frozen','manifest','augmentation')):
            raise ValueError('Parent or augmentation mismatch')
        lock_selection(dest/'protocol.json',protocol)
        runtime = read(JE/'runtime.json')
        write_json(dest/'runtime.json',dict(runtime,matched_to=JE.name))
        heads = dict(parent=net.ef)
        locks = {}
        for arm in base.ARMS:
            heads[arm] = reference(net,arm,protocol)
            locks[arm] = protocol['reference'][arm]
        val = base.extract(net,[base.Prefix(va,128)],runtime,'val')
        y = base.predictions(net.ef,val,False)
        audit = replay(va,dict(base=torch.from_numpy(y),valid=torch.from_numpy(np.isfinite(y)),
                       target=val['target']),folder,protocol['source'],smoke)
        short = [base.predictions(net.ef,val,base.retention(k))[:,:2] for k in ('JE','JA')]
        np.testing.assert_array_equal(*short)
        train = base.extract(net,[base.Prefix(tr,192),base.Prefix(tr,192,aug)],runtime,'train')
        original = read(JE/'baseline.json')['train']
        if not smoke and any(train['info'][k]!=original[k] for k in ('n','real_clips','reads','views','bytes')):
            raise ValueError('Changed exposure')
        write_json(dest/'baseline.json',dict(replay=audit,initial_equal_through=80,train=train['info'],val=val['info']))
        heads['JA'],locks['JA'] = base.fit(net,train,val,'JA',dest,ckpt,protocol)
        del train,val
        if base.signature(net)!=protocol['frozen'] or any(p.grad is not None for p in net.parameters()):
            raise ValueError('Parent changed')
        names = ['protocol.json','runtime.json','baseline.json','JA.csv','timing.json']
        if not smoke:
            lock_selection(dest/'TEST_LOCK.json',dict(parent=protocol['sha256'],**locks))
        if not (dest/'timing.json').exists():
            x = base.frames(next(c for c in va if c['frames']>=128),0,128)[None].cuda()
            write_json(dest/'timing.json',base.benchmark(net,heads,templates,x,tr))
        if smoke:
            mark_done(dest,names)
            return
        timing = read(dest/'timing.json')
        stats = base.endpoint(net,heads,va,runtime,folder,dest,'val',protocol,locks)
        agreement = compare_rows(dest/'val_reads.csv',JE/'val_reads.csv')
        faster = timing['JA']['all_ms'][0]<timing['two']['all_ms'][0]
        lock_selection(dest/'decision.json',dict(split='val',candidate=gate(stats,faster),faster=faster,replay=agreement))
        test = build_manifest(Path(manifest['root']),seed=cfg['data']['seed'],recent_frames=64,
                              local_frames=16,max_prefix=0,splits=('test',),minimum_frames=64)['test']
        if len(test)!=1267 or dev.intersection(c['patient'] for c in test) or len({c['patient'] for c in test})!=len(test):
            raise ValueError('Invalid held-out population')
        base.endpoint(net,heads,test,runtime,folder,dest,'test',protocol,locks)
        mark_done(dest,names+['TEST_LOCK.json','decision.json','val.json','val_reads.csv','test.json'])


if __name__=='__main__':
    main()
