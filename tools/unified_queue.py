"""Run with a single external flock. No scheduler or SSH connection needed."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from tools.unified_cr import bind,check,core,data,digest,private_cache,public,read,source

CARD,LV,MI = 'CardiacNet','GEMS_LV','EchoNSTE-MI'
COUNTS = {CARD:[376,47,47],LV:[162,20,21],MI:[579,68,74]}


def schedule(u,p):
    base,detail,stable = u/'base',u/'detail',u/'stable'
    common = ['--unified',u]
    def train(name):
        return name,base/name/'result',['unified_cr',u,p,name]
    yield 'ssl',u/'ssl/result',['unified_cr',u,p,'ssl']
    yield train(CARD)
    yield 'SpatialExit',detail/CARD/'result',['cohort_detail',CARD,base,detail,'--semantic',*common]
    yield train(LV)
    yield 'Stable',stable/'result',['gems_stable',base,p,stable,*common]
    yield 'Detail',detail/LV/'result',['cohort_detail',LV,base,detail,'--private',p,'--stable',stable,*common]
    yield 'Bi',u/'bi',['gems_biplane',base,detail,p,u/'bi','--stable',stable,*common]
    yield train(MI)


def verify(u,name,d):
    done = read(d/'DONE.json')
    if name=='ssl':
        source(u)
        for i in range(1,401):
            e = read(d/f'epoch_{i:04d}.json')
            assert e['epoch']==i and e['steps']==163 and sum(e['samples'].values())==10375
            if i%100==0:
                path = d.parent/'ckpt'/f'epoch_{i:04d}.pt'
                assert core.file_hash(path)==done['checkpoints'][path.name]
        return
    lock = read(d/'VAL_LOCK.json')
    assert lock['identity']==digest(read(d/'plan.json'))
    if name in COUNTS:
        assert lock==check(u,d.parent)
        assert done==dict(lock,TEST=done['TEST'])
        assert done['TEST']['joint_loss']['n']==COUNTS[name][-1]
        assert core.file_hash(d.parent/'ckpt/ft_selected.pt')==lock['finetuning']['sha']
        return
    assert {'plan','VAL_LOCK','test','val'}<=done.keys()
    for k,v in done.items():
        assert v==core.file_hash(d/(k+'.json'))
    assert done['val']==lock['val']
    test = read(d/'test.json')
    if name=='Bi':
        assert test['n']==21
    else:
        assert core.file_hash(d.parent/'ckpt/best.pt')==lock['sha']
        if name=='Stable':
            assert test['joint_loss']['n']==21
        else:
            assert test['counts']['cases']==(47 if name=='SpatialExit' else 21)


def seal(u,name,d):
    verify(u,name,d)
    receipts = u/'receipts'
    receipts.mkdir(exist_ok=True)
    archive = receipts/(name+'.tgz')
    files = sorted(d.glob('*.json'))
    hashes = {f.name:core.file_hash(f) for f in files}
    record = receipts/(name+'.json')
    if record.exists():
        assert read(record)==dict(files=hashes,sha=core.file_hash(archive))
        return
    tmp = archive.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as t:
        for f in files:
            t.add(f,arcname=f.name)
    tmp.replace(archive)
    bind(record,dict(files=hashes,sha=core.file_hash(archive)))
    print('SEALED',name,core.file_hash(archive),flush=True)


def main(u,p):
    os.umask(0o077)
    assert __debug__ and u.is_absolute() and p.is_absolute()
    u.mkdir(exist_ok=True)
    private_cache(p)
    assert (p/'full.zip').is_file()
    _,ids = public()
    for name,counts in COUNTS.items():
        s = data.summary(data.cohorts(name))
        assert [s[k]['cases'] for k in data.SPLITS]==counts
    tasks = list(schedule(u,p))
    code = {str(f.relative_to(HERE.parent)):core.file_hash(f) for folder in ('tools','research_pipeline','models')
            for f in (HERE.parent/folder).rglob('*.py')}
    plan = dict(stages={name:list(map(str,cmd)) for name,_,cmd in tasks},
                order=[a for a,_,_ in tasks],code=digest(code),inputs=ids)
    bind(u/'queue.json',plan)
    print('PLAN',plan['order'],os.getpid(),os.getsid(0),flush=True)
    for name,d,cmd in tasks:
        print(time.ctime(),name,flush=True)
        try:
            if not (d/'DONE.json').exists():
                assert shutil.disk_usage(u).free>12*2**30
                for mode in ('smoke','run'):
                    print(time.ctime(),name,mode,flush=True)
                    subprocess.run([sys.executable,'-Bu',HERE/(cmd[0]+'.py'),*cmd[1:],mode],check=True)
            seal(u,name,d)
        except Exception:
            core.save(u/'failure.json',dict(stage=name,time=time.time()))
            raise
    bind(u/'COMPLETE.json',{name:read(u/'receipts'/(name+'.json'))['sha'] for name,_,_ in tasks})


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
