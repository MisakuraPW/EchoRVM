"""One detached, serial overnight queue. Re-entry resumes the same immutable manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import verify_done,write_json,file_hash
from research_pipeline.config import safe_name

HERE = Path(__file__).resolve().parents[1]
FS = Path('/root/autodl-fs')
TMP = Path('/root/autodl-tmp')


def owner(pid,started,folder):
    p = Path('/proc')/str(pid)
    try:
        fields = (p/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z' or int(fields[19])!=started:
            return False
        return (p/'cwd').resolve(strict=True)==Path(folder).resolve(strict=True)
    except (FileNotFoundError,ProcessLookupError):
        return False


def verify_package(path):
    with tarfile.open(path,'r:gz') as archive:
        expected = json.load(archive.extractfile('SHA256.json'))
        if not expected or set(archive.getnames())!=set(expected)|{'SHA256.json'}:
            raise ValueError('Wrong result file set')
        for key,value in expected.items():
            if not archive.getmember(key).isfile() or hashlib.sha256(archive.extractfile(key).read()).hexdigest()!=value:
                raise ValueError('Invalid result: '+key)
    return file_hash(path)


def resources():
    cap = {str(p):round(shutil.disk_usage(p).free/2**30,2) for p in (TMP,FS)}
    if min(cap.values())<10:
        raise RuntimeError('Under 10 GiB available: '+str(cap))
    return cap


def gpu():
    def query(*args):
        return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader'],text=True,timeout=30).strip()
    return query('--query-gpu=uuid'),query('--query-compute-apps=pid')


class Queue:
    def __init__(self,plan):
        self.plan = plan
        self.path = HERE/'night'
        self.path.mkdir(exist_ok=True)
        self.name = 'preflight'

    def note(self,state,**kv):
        obj = dict(phase=state,task=self.name,pid=os.getpid(),time=time.strftime('%FT%T%z'),**kv)
        write_json(self.path/'status.json',obj)
        with (self.path/'events.jsonl').open('a') as f:
            print(json.dumps(obj),file=f)
        print(json.dumps(obj),flush=True)

    def preflight(self):
        if gpu()[0]!=self.plan['gpu']:
            raise RuntimeError('Wrong device or multiple GPUs')
        if not str(Path(sys.executable)).startswith('/root/miniconda3/envs/echocardmae/'):
            raise RuntimeError('Unexpected Python environment')
        for name,sha in self.plan['files'].items():
            if file_hash(name)!=sha:
                raise ValueError('Deployment changed: '+name)
        seen = set()
        for task in self.plan['jobs']:
            key = safe_name(task['tag'])
            if key in seen:
                raise ValueError('Duplicate run tag')
            seen.add(key)
            for script in [task['runner'],task['report']]:
                if not (Path(task['cwd'])/'tools'/script).is_file():
                    raise FileNotFoundError(script)
        return resources()

    def waiting(self):
        while True:
            live = [p for p in self.plan['parents'] if owner(**p)]
            if not live:
                return
            self.note('waiting_prior',owners=[p['pid'] for p in live],
                      predecessor=live[-1]['folder'])
            time.sleep(30)

    def idle(self):
        while True:
            device,active = gpu()
            if device!=self.plan['gpu']:
                raise RuntimeError('Device changed')
            if not active:
                return
            self.note('waiting_busy_gpu',active=active)
            time.sleep(30)

    def launch(self,task,args,phase):
        log = self.path/(self.name+'.log')
        for attempt in (1,2):
            self.idle()
            self.note(phase,attempt=attempt,free_gib=resources(),log=str(log),args=args)
            with log.open('a') as f:
                print(time.ctime(),phase,attempt,flush=True,file=f)
                process = subprocess.Popen([sys.executable,'-u',*args],cwd=task['cwd'],
                           stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                while True:
                    try:
                        code = process.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        self.note(phase,attempt=attempt,child=process.pid,log=str(log),bytes=log.stat().st_size)
            if code==0:
                return
            self.note('attempt_failed',code=code,attempt=attempt,log=str(log))
            if attempt==2 or phase=='package':
                raise RuntimeError('Stopped on failed step: '+str(args))
            time.sleep(15)

    def job(self,task):
        self.name = task['tag']
        root = Path(task['result'])/self.name
        stage = task['stage']
        output = TMP/(self.name+'_pure.tgz')
        def complete(folder):
            return all(verify_done(folder/key) for key in ('',stage,task['end']))
        if not complete(root):
            if output.exists():
                raise RuntimeError('Existing archive with incomplete source: '+str(output))
            # Same cwd, configuration and run tag. cli.execute checks plan/identity,
            # loads last.pt and refuses a changed execution grouping.
            for mode,folder in [('smoke',root.with_name(self.name+'_smoke')),('run',root)]:
                if complete(folder):
                    continue
                self.launch(task,['tools/'+task['runner'],mode,*task['extra'],'--tag',self.name],mode)
                if not complete(folder):
                    raise RuntimeError('No verified result for '+str(folder))
        end = root/task['end']
        sealed = json.loads((end/'DONE.json').read_text())
        if 'TEST_LOCK.json' not in sealed or task['test'] not in sealed:
            raise ValueError('Incomplete official evaluation')
        args = ['tools/'+task['report'],str(root),str(output),*task['export']]
        if not output.exists():
            self.launch(task,args,'package')
        self.note('sealed',archive=str(output),sha256=verify_package(output),
                  end_seal=file_hash(end/'DONE.json'))

    def run(self):
        import fcntl
        with (self.path/'owner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                self.note('preflight',free_gib=self.preflight(),jobs=[j['tag'] for j in self.plan['jobs']])
                self.waiting()
                for job in self.plan['jobs']:
                    self.job(job)
                self.note('completed')
            except BaseException as error:
                self.note('blocked',reason=repr(error),detail=traceback.format_exc()[-1800:])
                raise


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('--check',action='store_true')
    opt = p.parse_args()
    q = Queue(json.loads(opt.manifest.read_text()))
    if opt.check:
        print(q.preflight(),[(d['pid'],owner(**d)) for d in q.plan['parents']])
    else:
        q.run()
