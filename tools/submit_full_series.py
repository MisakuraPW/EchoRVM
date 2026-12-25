"""One offline queue; no daemon, no polling. Reinvoke the same command to resume."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parents[1]
ORDER = ('dynamic','CAMUS','TED','CardiacNet','GEMS_LV','EchoNSTE-MI')


def read(path):
    return json.loads(path.read_text())


def verify(base,name,smoke):
    if name=='dynamic':
        d = base/name/'result'/('fresh_dynamic_smoke' if smoke else 'fresh_dynamic')
        sys.path.insert(0,str(HERE))
        from research_pipeline.artifacts import verify_done
        assert verify_done(d)
        if not smoke:
            assert (d/'TEST_LOCK.json').is_file() and (d/'test.json').is_file()
    else:
        d = (base/'smoke' if smoke else base)/name/'result'
        done = read(d/'DONE.json')
        assert read(d/'plan.json')['smoke']==smoke
        assert done['pretraining']['epoch']==(1 if smoke else 400)
        if not smoke:
            lock = read(d/'VAL_LOCK.json')
            assert done['TEST']['joint_loss']['n']>0 and all(done[k]==v for k,v in lock.items())
            from research_pipeline.artifacts import file_hash
            for prefix,key in [('ssl','pretraining'),('ft','finetuning')]:
                assert file_hash(d.parent/'ckpt'/(prefix+'_selected.pt'))==lock[key]['sha']


def preflight(base):
    if shutil.disk_usage(base).free<12*2**30:
        raise RuntimeError('Insufficient checkpoint space')
    used = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                                    '--format=csv,noheader,nounits'],text=True)
    if int(used.strip())>=500:
        raise RuntimeError('GPU occupied; will not acquire')


def main(base,check):
    os.umask(0o077)
    assert __debug__ and base.is_absolute() and base.is_dir()
    lock = (base/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    preflight(base)
    for name in ORDER:
        verify(base,name,True)
    print('Validated six training-only smoke gates',flush=True)
    if check:
        return
    failures = []
    def event(name,state):
        entry = json.dumps(dict(dataset=name,state=state,time=time.time(),pid=os.getpid()))
        print(entry,flush=True)
        with (base/'events.jsonl').open('a') as log:
            print(entry,file=log,flush=True)
            os.fsync(log.fileno())
    event(list(ORDER),'submitted')
    for name in ORDER:
        preflight(base)
        args = ['tools/run_full_dynamic.py'] if name=='dynamic' else ['tools/run_full_cohort.py',name]
        event(name,'start')
        with (base/(name+'.log')).open('a') as log:
            rc = subprocess.call([sys.executable,'-B','-u',*args,str(base/name),'run'],cwd=HERE,
                                 stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
        if rc:
            failures.append(name)
            event(name,'failed:'+str(rc))
            continue
        verify(base,name,False)
        event(name,'verified')
    event(failures,'incomplete' if failures else 'complete')
    return int(bool(failures))


if __name__=='__main__':
    sys.exit(main(Path(sys.argv[1]),sys.argv[2]=='check') if sys.argv[2] in ('check','run') else 2)
