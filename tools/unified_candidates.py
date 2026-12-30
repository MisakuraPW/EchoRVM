"""Manual, non-waiting launcher for the three pinned unified-v1 transfers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time

FS = Path('/root/autodl-fs')
TMP = Path('/root/autodl-tmp')
V1 = FS/'unified_cr_v1_20261229'
CODE = TMP/'uni_candidates_20261229'
PRIVATE = TMP/'private/gems_bu_20261228'
DEST = FS/'unified_candidates_20261229'
LOCK = FS/'cr_full_20261226_01/queue.lock'
CARD, GEMS, MI = 'CardiacNet', 'GEMS_LV', 'EchoNSTE-MI'
SSL = '3908f875e62eb6482d50d412c437eb4d3738bd867ba7b41775ed125a485052e9'
SNAPS = {
    'C-Equal': ('c_deploy_9ce7be1', 'cardiac_deploy', '804a8a8efa59a3221e9bf2e6dc24f3b8186d80263b797c04d7184d60fa84cf7a'),
    'G-Contrast': ('g_contrast_80a10cb', 'gems_contrast', 'f220b7b232774215f4d95f5261295249a312caaf003bb4de6ab58bcbf34dfe59'),
    'MI-LPFT': ('mi_lpft_2f4845d', 'mi_lpft', '0230d3639995685b1cf4352d1198a3dd64bd5ecf4b8216c17ef2223559a5dc38'),
}
BASE = {'ssl':'ssl/result', CARD:'base/CardiacNet/result', 'SpatialExit':'detail/CardiacNet/result',
        GEMS:'base/GEMS_LV/result', 'Stable':'stable/result', 'Detail':'detail/GEMS_LV/result',
        'Bi':'bi', MI:'base/EchoNSTE-MI/result'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def bind(p, value):
    if p.exists():
        assert read(p) == value, f'identity mismatch: {p.name}'
    else:
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
        tmp.replace(p)


def snapshots():
    for name, (folder, entry, expected) in SNAPS.items():
        archive = CODE/(folder+'.tgz')
        assert sha(archive) == expected
        root = CODE/folder
        assert root.resolve() == root
        with tarfile.open(archive) as tf:
            known = set()
            for m in tf:
                if m.isfile():
                    path = root/m.name
                    assert path.resolve() == path and path.is_relative_to(root)
                    assert sha(path) == hashlib.sha256(tf.extractfile(m).read()).hexdigest()
                    known.add(path)
        assert root/'tools'/(entry+'.py') in known
        assert not set(root.rglob('*.py'))-known
        print('verified code', name, folder)
    assert sha(PRIVATE/'cache/GEMS_LV/DONE.json') == 'ffe3826592fb5970386f5f0e82b71777f33b3a6c6e97fcb76712f2faa23f5786'
    assert (PRIVATE/'full.zip').is_file()
    assert sha(V1/'ssl/ckpt/epoch_0400.pt') == SSL


def manifest(folder):
    return {p.name:sha(p) for p in folder.glob('*.json')}


def baseline():
    # The original queue wrote COMPLETE only after all eight seals.
    if not (V1/'COMPLETE.json').is_file():
        raise RuntimeError('v1 not complete; no run started')
    complete = read(V1/'COMPLETE.json')
    assert set(complete) == set(BASE)
    for key, folder in BASE.items():
        receipt = read(V1/'receipts'/(key+'.json'))
        assert complete[key] == receipt['sha'] == sha(V1/'receipts'/(key+'.tgz'))
        assert receipt['files'] == manifest(V1/folder)
    done = read(V1/'ssl/result/DONE.json')
    assert done['checkpoints']['epoch_0400.pt'] == SSL
    origin = dict(epoch=400, sha=SSL, identity=done['identity'])
    for name in (CARD,GEMS,MI):
        d = V1/BASE[name]
        lock = read(d/'VAL_LOCK.json')
        assert lock['pretraining'] == origin and lock['identity'] == digest(read(d/'plan.json'))
        assert sha(d.parent/'ckpt/ft_selected.pt') == lock['finetuning']['sha']
    return complete, origin


def idle():
    def query(*args):
        return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True).strip()
    if query('--query-compute-apps=pid') or int(query('--query-gpu=memory.used')) > 512:
        raise RuntimeError('GPU occupied; not waiting')
    if shutil.disk_usage(FS).free < 12*2**30:
        raise RuntimeError('insufficient free space')


def command(name, mode):
    folder, entry, _ = SNAPS[name]
    args = [sys.executable,'-Bu','tools/'+entry+'.py',str(V1)]
    if name == 'G-Contrast':
        args.append(str(PRIVATE))
    return CODE/folder, args + [str(DEST/name), mode]


def smoke_check(name, root):
    if name == 'C-Equal':
        check = root/'smoke/base'/CARD/'result/TRAIN_CHECK.json'
        assert read(check)['pretraining']['sha'] == SSL
        assert (root/'smoke/detail/smoke'/CARD/'result/DONE.json').is_file()
    elif name == 'G-Contrast':
        p = root/'preflight'
        assert (p/'stable/smoke/result/DONE.json').is_file()
        assert (p/'detail/smoke'/GEMS/'result/DONE.json').is_file()
        assert (p/'bi/smoke/smoke.json').is_file()
    else:
        assert read(root/'smoke/result/DONE.json')['pretraining']['sha'] == SSL


def ft(d, origin, n):
    lock, done = read(d/'VAL_LOCK.json'), read(d/'DONE.json')
    assert lock['pretraining'] == origin and lock['identity'] == digest(read(d/'plan.json'))
    assert all(done[k] == v for k,v in lock.items())
    assert sha(d.parent/'ckpt/ft_selected.pt') == lock['finetuning']['sha']
    assert done['TEST'].get('joint_loss',done['TEST'])['n'] == n
    return lock


def exit_lock(d, key, parent, n):
    p, lock = read(d/'plan.json'), read(d/'VAL_LOCK.json')
    assert p[key] == parent and not p.get('smoke') and digest(p) == lock['identity']
    assert lock['val'] == sha(d/'val.json')
    hashes = read(d/'DONE.json')
    assert {'plan','VAL_LOCK','val','test'} <= hashes.keys()
    assert all(sha(d/(k+'.json')) == v for k,v in hashes.items())
    if 'sha' in lock:
        assert sha(d.parent/'ckpt/best.pt') == lock['sha']
    test = read(d/'test.json')
    if 'counts' in test:
        assert test['counts']['cases'] == n
    else:
        assert test.get('joint_loss',test)['n'] == n
    return lock


def verify(name, p, origin):
    if name in ('MI-LPFT','MI-Anchor'):
        ft(p/'result', origin, 74)
        assert read(p/'result/plan.json')['baseline_lock'] == sha(V1/BASE[MI]/'VAL_LOCK.json')
    elif name == 'C-Equal':
        choice = read(p/'DEPLOY_SELECTION.json')
        assert read(p/'DEPLOY_DONE.json')['enabled'] == choice['enabled']
        assert choice['enabled'] == (p/'deploy').exists()
        for base in [p]+([p/'deploy'] if choice['enabled'] else []):
            d = base/'base'/CARD/'result'
            ref = read(d/'plan.json')['reference']
            assert ref == read(V1/BASE[CARD]/'VAL_LOCK.json')
            lock = ft(d, origin, 47)
            if base == p:
                assert choice['parent'] == lock['identity']
            else:
                assert read(d/'plan.json')['selection'] == choice
            exit_lock(base/'detail'/CARD/'result','source',lock,47)
    else:
        ref = read(V1/BASE[GEMS]/'VAL_LOCK.json')
        lock = exit_lock(p/'stable/result','parent',ref,21)
        parent = dict(original=ref, identity=lock['identity'],finetuning=lock)
        dl = exit_lock(p/'detail'/GEMS/'result','source',parent,21)
        assert read(p/'bi/plan.json')['exit_lock'] == dl
        exit_lock(p/'bi','source',parent,21)



def seal(name, p, origin, *, destination=None):
    verify(name, p, origin)
    dest = (destination or DEST)/'receipts'
    dest.mkdir(exist_ok=True)
    # Only aggregate protocol, epoch and evaluation reports emitted by pinned scripts.
    allowed = re.compile(r'(?:plan|protocol|VAL_LOCK|DONE|val|test|ft_[0-9]{4}|training_counts|'
                         r'history|panel|initialization|DEPLOY_SELECTION|DEPLOY_DONE)\.json')
    files = {}
    for f in sorted(p.rglob('*.json')):
        assert f.resolve() == p.resolve()/f.relative_to(p) and allowed.fullmatch(f.name)
        files[f.relative_to(p).as_posix()] = sha(f)
    archive = dest/(name+'.tgz')
    receipt = dest/(name+'.json')
    if not receipt.exists():
        tmp = archive.with_suffix('.tmp')
        with tarfile.open(tmp, 'w:gz') as tf:
            for k in files:
                tf.add(p/k, arcname=k)
        tmp.replace(archive)
    with tarfile.open(archive) as tf:
        assert tf.getnames() == list(files)
        for item in tf:
            assert item.isfile() and hashlib.sha256(tf.extractfile(item).read()).hexdigest() == files[item.name]
    summary = dict(files=files,sha=sha(archive))
    bind(receipt,summary)
    print('SEALED',name,summary['sha'],flush=True)
    return summary['sha']


def continuation(complete, origin):
    global DEST, SNAPS
    old = DEST
    assert sha(old/'queue.json') == '593c7bf285316207665ffc033e5f0a727ebd22433e3f29d9fd70c8445a7804e0'
    assert read(old/'queue.json')['v1'] == complete
    assert not any((old/n).exists() for n in ('G-Contrast', 'MI-LPFT'))
    assert sha(old/'receipts/C-Equal.json') == '5fffa2898b4df66249979e2958af583c4ec946b1904e7fa007329296d7bac7e7'
    assert sha(old/'receipts/C-Equal.tgz') == '38c429ae0393a26bd6107fcf93d20ffd3b2a4296ae9372f6dc7eb376b0aaeebf'
    parent = seal('C-Equal',old/'C-Equal/formal',origin)
    DEST = FS/'unified_followup_63e0485'
    SNAPS = {'G-Contrast': ('g_contrast_63e0485','gems_contrast',
                            '13fc3a182723ddea7980608bef0608fc7d487daf7554161c312c1b85ca86f2e1'),
             'MI-LPFT': SNAPS['MI-LPFT']}
    return {'C-Equal': parent}


def run(after_card=False):
    import fcntl
    # Use the same host mutex as v1, including in child processes if launcher exits.
    with LOCK.open('rb') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete, origin = baseline()
        idle()
        results = continuation(complete, origin) if after_card else {}
        snapshots()
        assert not DEST.is_symlink() and DEST.resolve() == FS.resolve()/DEST.name
        DEST.mkdir(exist_ok=True)
        bind(DEST/'queue.json',dict(code=sha(Path(__file__)),v1=complete,
             order=list(SNAPS),archives={n:a[2] for n,a in SNAPS.items()}))
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        for name in SNAPS:
            job = DEST/name
            formal = job/'formal'
            assert formal.resolve() == DEST.resolve()/name/'formal'
            final = {'C-Equal':'DEPLOY_DONE.json','MI-LPFT':'result/DONE.json',
                     'G-Contrast':'DONE.json'}[name]
            if not (formal/final).exists():
                for mode in ('smoke','run'):
                    if mode == 'smoke' and formal.exists():
                        smoke_check(name,job)
                        continue
                    idle()
                    cwd, args = command(name,mode)
                    print(time.ctime(),name,mode,flush=True)
                    subprocess.run(args,cwd=cwd,env=env,pass_fds=(handle.fileno(),),check=True)
                    if mode == 'smoke':
                        smoke_check(name,job)
            results[name] = seal(name,formal,origin)
        bind(DEST/'COMPLETE.json',results)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Python assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','run','after-card'])
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'preflight':
        snapshots()
        print('CPU only; v1 complete marker:',(V1/'COMPLETE.json').is_file())
    else:
        run(args.action == 'after-card')
