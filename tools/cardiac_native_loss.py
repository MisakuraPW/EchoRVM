"""Manual C-Deploy segmentation-only transfer with native and canvas supervision."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tarfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import cohort_detail as detail, unified_candidates as q, unified_cr as u

NAME = q.CARD
SOURCE = q.DEST/'C-Equal/formal/deploy'
BASE = SOURCE/'base'/NAME
REFERENCE = SOURCE/'detail'/NAME
ROOT = q.FS/'cardiac_native_loss_v1'
ANCHOR = q.FS/'mi_anchor_v1'
FT = '9ead19cfdcdda946923ba9e4ba86c074239c1404b0e2b0991fce702331bc5650'
EXIT = 'd70f37a85ef284e9911f0be71a04edba66c05538d727ecd84c30a3d61827d998'
VAL = '2e5c18915ba71687e2b123a361523f4ede6c8b022e8c3e5225572683fdc21bcb'


def sources():
    receipt = q.DEST/'receipts/C-Equal.json'
    assert q.sha(receipt)=='5fffa2898b4df66249979e2958af583c4ec946b1904e7fa007329296d7bac7e7'
    files = q.read(receipt)['files']
    for f in ('base/CardiacNet/result/plan.json','base/CardiacNet/result/VAL_LOCK.json',
              'detail/CardiacNet/result/plan.json','detail/CardiacNet/result/VAL_LOCK.json',
              'detail/CardiacNet/result/val.json'):
        assert q.sha(SOURCE/f)==files['deploy/'+f]
    base = q.read(BASE/'result/plan.json')
    parent = q.read(BASE/'result/VAL_LOCK.json')
    assert q.digest(base)==parent['identity'] and base['arm']=='C-Deploy'
    assert base['selection']['enabled'] and base['selection']['window']['epoch']==16
    assert parent['pretraining']==base['unified']==u.source(q.V1)
    assert parent['pretraining']['sha']==q.SSL
    assert parent['finetuning']['epoch']==16 and parent['finetuning']['sha']==FT
    assert q.sha(BASE/'ckpt/ft_selected.pt')==FT
    plan = q.read(REFERENCE/'result/plan.json')
    lock = q.read(REFERENCE/'result/VAL_LOCK.json')
    assert plan['source']==parent and lock['identity']==q.digest(plan)
    assert not plan['smoke'] and plan['seed']==42 and plan['min_native_foreground']==1000
    assert plan['semantic']==q.sha(Path(detail.spatial_exit.__file__))
    assert lock['epoch']==19 and lock['val']==VAL
    assert q.sha(REFERENCE/'ckpt/best.pt')==lock['sha']==EXIT
    return parent


def isolated():
    assert ROOT.resolve()==q.FS.resolve()/ROOT.name and not ROOT.is_symlink()
    if ROOT.exists():
        assert not any(p.is_symlink() for p in ROOT.rglob('*'))
        assert not any(ROOT.iterdir()) or (ROOT/'protocol.json').is_file()


def previous():
    done = q.read(ANCHOR/'COMPLETE.json')
    receipt = q.read(ANCHOR/'receipts/MI-Anchor.json')
    assert done['MI-Anchor']==receipt['sha']==q.sha(ANCHOR/'receipts/MI-Anchor.tgz')
    formal = ANCHOR/'formal'
    assert receipt['files']=={p.relative_to(formal).as_posix():q.sha(p) for p in formal.rglob('*.json')}
    assert q.read(formal/'result/plan.json')['arm']=='MI-Anchor'
    q.verify('MI-Anchor',formal,u.source(q.V1))
    return receipt['sha']


def decision(new,old):
    assert new['counts']==old['counts']
    assert new['online']['equal_outputs']==old['online']['equal_outputs']==70
    delta = {k:new[k]['detail']['dice']-old[k]['detail']['dice']
             for k in ('complete_native','complete224','native','grid224')}
    safe = all(sum(new[k]['detail']['padding'][1:])==0 for k in ('complete224','grid224'))
    keep = (delta['complete_native']>=.002-1e-12 and delta['complete224']>=-.001-1e-12
            and delta['native']>=-.001-1e-12 and safe)
    return dict(delta=delta,no_padding_fp=safe,candidate=keep)


def arguments(mode):
    return argparse.Namespace(name=NAME,source=SOURCE/'base',dest=ROOT/'detail',mode=mode,
        equal_source=q.V1,stable=None,semantic=True,temporal=None,field=False,unified=None,
        native_loss=dict(parent=FT,reference=EXIT,val=VAL,weights=[.5,.5],
                         code=q.sha(Path(__file__)),padding_fp_limit=0))


def seal(d):
    files = {k+'.json':q.sha(d/(k+'.json')) for k in
             ('plan','history','training_counts','val','test','VAL_LOCK','DONE')}
    archive = ROOT/'aggregate.tgz'
    if not archive.exists():
        tmp = archive.with_suffix('.tmp')
        with tarfile.open(tmp,'w:gz') as tf:
            for k in files:
                tf.add(d/k,arcname=k)
        tmp.replace(archive)
    with tarfile.open(archive) as tf:
        assert tf.getnames()==list(files)
        for m in tf:
            assert m.isfile() and hashlib.sha256(tf.extractfile(m).read()).hexdigest()==files[m.name]
    q.bind(ROOT/'COMPLETE.json',dict(sha=q.sha(archive),files=files))
    print('SEALED C-NativeLoss',q.sha(archive))


def run():
    import fcntl
    with q.LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = previous()
        q.idle()
        isolated()
        parent = sources()
        ROOT.mkdir(exist_ok=True)
        q.bind(ROOT/'protocol.json',dict(upstream=prior,arm='C-NativeLoss',config=arguments('run').native_loss))
        start = time.monotonic()
        u.torch.cuda.reset_peak_memory_stats()
        for mode in ('smoke','run'):
            args = arguments(mode)
            detail.run(args)
            d = args.dest/('smoke' if mode=='smoke' else '')/NAME/'result'
            plan = q.read(d/'plan.json')
            assert plan['source']==parent and plan['native_loss']==args.native_loss
            assert plan['smoke']==(mode=='smoke') and q.digest(plan)==q.read(d/'VAL_LOCK.json')['identity']
            for k,h in q.read(d/'DONE.json').items():
                assert q.sha(d/(k+'.json'))==h
        chosen = q.exit_lock(d,'source',parent,47)
        best = max(q.read(d/'history.json'),key=lambda r:r['dice'])
        assert chosen['epoch']==best['epoch'] and chosen['dice']==best['dice']
        assert q.read(d/'test.json')['online']['equal_outputs']==69
        assert chosen['decision']==decision(q.read(d/'val.json'),q.read(REFERENCE/'result/val.json'))
        print(chosen['decision'],'elapsed',time.monotonic()-start,'peak',u.torch.cuda.max_memory_allocated())
        seal(d)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument('action',choices=['preflight','run'])
    if cli.parse_args().action=='preflight':
        isolated()
        sources()
        assert not u.torch.cuda.is_initialized()
        print('CPU only; e16 and SpatialExit e19 verified; prior complete:',(ANCHOR/'COMPLETE.json').exists())
    else:
        run()
