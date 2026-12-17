"""One-shot Linux handoff from the existing JO PID to JO2. Never start or restart JO."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

BASE = Path('/root/autodl-fs')
PARENT = BASE/'outputs_ar_jo/result/ar_jo_20261217'
TAG = 'ar_jo2_20261217'
RESULT = BASE/'outputs_ar_jo2/result'/TAG
HERE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sealed(directory):
    files = json.loads((directory/'DONE.json').read_text())
    if not files or any(digest(directory/k)!=v for k,v in files.items()):
        raise ValueError(f'Unsealed results: {directory}')


def archive(folder, files):
    target = HERE/(folder.name+'_results.tar.gz')
    with tarfile.open(target,'x:gz') as tar:
        for key in files:
            path = folder/key
            if not path.is_file() or path.is_symlink() or path.suffix not in {'.json','.csv','.png'}:
                raise ValueError('Only regular result files')
            tar.add(path,arcname=key,recursive=False)
    print('RESULT',target,digest(target),flush=True)


def idle():
    while True:
        output = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        if not output.strip():
            return
        print('Waiting for GPU; no tasks will be stopped',flush=True)
        time.sleep(30)


def run(pid, check=False):
    lock = PARENT/'joint_stream/RUNNING.lock'
    proc = Path('/proc')/str(pid)/'cmdline'
    cmd = proc.read_bytes()
    if (json.loads(lock.read_text())['pid']!=pid or
            not cmd.endswith(b'tools/run_ar_jo.py\x00run\x00--tag\x00ar_jo_20261217\x00')):
        raise RuntimeError('Not the active JO runner')
    if any(p.exists() for p in (RESULT,RESULT.with_name(TAG+'_smoke'))):
        raise FileExistsError('Existing JO2 run')
    print('WAITING',pid,'JO training + natural VAL/TEST + sensitivity VAL/TEST',flush=True)
    if check:
        return
    while True:
        try:
            if proc.read_bytes()!=cmd:
                break
        except FileNotFoundError:
            break
        time.sleep(15)
    if lock.exists():
        raise RuntimeError('JO exited with a live lock; not starting JO2')
    for name in ('JO','joint_stream','sensitivity'):
        sealed(PARENT/name)
    files = ['JO/'+k for k in ('metrics.csv','summary.json','runtime.json','curves.png')]
    for name in ('joint_stream','sensitivity'):
        files.extend(name+'/'+k for k in ['DONE.json',*json.loads((PARENT/name/'DONE.json').read_text())])
    archive(PARENT,files)
    print('JO sealed. Starting fixed-pair check.',flush=True)
    for action in ('smoke','run'):
        idle()
        subprocess.run([sys.executable,'-u','tools/run_ar_jo2.py',action,'--tag',TAG],cwd=HERE,check=True)
        if action=='smoke':
            sealed(RESULT.with_name(TAG+'_smoke'))
    sealed(RESULT)
    archive(RESULT,['DONE.json',*json.loads((RESULT/'DONE.json').read_text())])
    print('COMPLETE',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid',type=int,required=True)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    with (HERE/'jo2_handoff.lock').open('a') as handle:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.pid,args.check)
