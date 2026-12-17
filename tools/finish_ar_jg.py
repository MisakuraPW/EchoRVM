"""Recover a sealed JG fit interrupted after VAL without fitting or selecting again."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tools import run_ar_jg as run
from tools.run_ar_t2 import load_net


def finish(tag):
    cfg,templates,p,path,folder = run.plan(tag,False)
    dest,ckpt = run.ROOT/'result'/tag,run.ROOT/'ckpt'/tag
    with run.run_lock(dest):
        if run.verify_done(dest):
            return
        protocol = run.read(dest/'protocol.json')
        if p['code'][0]!=protocol['code'][0]:
            raise ValueError('Changed runner')
        manifest_path = cfg['data']['ef_recipe']['data']['manifest']
        manifest = run._load_manifest(manifest_path)
        net = load_net(dict(source='JS1'),path,templates[1])
        if dict(p,code=protocol['code'],manifest=run.file_hash(manifest_path),frozen=run.signature(net))!=protocol:
            raise ValueError('Changed protocol')
        lock = run.read(dest/'TEST_LOCK.json')
        best = lock['JG']
        if lock['parent']!=p['sha256'] or best['sha256']!=run.file_hash(ckpt/'best.pt'):
            raise ValueError('Invalid weights')
        stats = run.read(dest/'val.json')
        with (dest/'metrics.csv').open(encoding='utf-8-sig') as f:
            winner = min(csv.DictReader(f),key=lambda r:float(r['instant']))
        if (int(winner['epoch'])!=best['epoch'] or
                abs(best['instant']-stats['groups']['all']['instant']['JG'])>1e-5):
            raise ValueError('VAL mismatch')
        saved = torch.load(ckpt/'best.pt',map_location='cpu',weights_only=False)
        if saved['source']!=p['sha256'] or saved['epoch']!=best['epoch']:
            raise ValueError('Source mismatch')
        model = run.jg.Readout(torch.zeros(1,1),torch.ones(1,1,dtype=torch.bool))
        model.load_state_dict(saved['model'],strict=True)
        model.cuda().eval()
        run.lock_selection(dest/'decision.json',dict(candidate=bool(run.jg.gate(stats['groups'])),
                    split='val',joint_score=stats['joint_score']))
        print('Locked',lock,flush=True)
        dev = {c['patient'] for k in ('train','val') for c in manifest[k]}
        test = run.build_manifest(Path(manifest['root']),seed=cfg['data']['seed'],recent_frames=64,
                                  local_frames=16,max_prefix=0,splits=('test',),minimum_frames=64)['test']
        if dev.intersection(c['patient'] for c in test) or len({c['patient'] for c in test})!=len(test):
            raise ValueError('Split overlap')
        cache = run.extract(net,test,run.read(dest/'runtime.json'),'test')
        run.endpoint(net,model,test,cache,folder,'test',dest,protocol)
        run.write_json(dest/'recovery.json',dict(script=run.file_hash(__file__),code=p['code'],epochs_added=0))
        run.mark_done(dest,['protocol.json','runtime.json','timing.json','metrics.csv','baseline.json',
                            'TEST_LOCK.json','decision.json','val.json','val_reads.csv','test.json','recovery.json'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',type=run.safe_name,required=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    finish(parser.parse_args().tag)
