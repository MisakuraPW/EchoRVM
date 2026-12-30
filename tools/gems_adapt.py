"""Manual GEMS TRAIN-only adaptation of the sealed public v1 encoder."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import sys
import tarfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import unified_candidates as q, unified_cr as u
from tools import gems_stable, cohort_detail, gems_biplane
from tools.gems_contrast import val_summary
from tools.unified_cr import bind, core, data, digest, load, read, torch

NAME = q.GEMS
ROOT = q.FS/'g_adapt_v1_80'
PREV = q.FS/'unified_followup_63e0485'
SCRIPT = Path(__file__).resolve()
TRAIN_SHA = '89db8a503b96639869094c0a822e320870fd64da50b4979e0e1ebbbb6cb558b5'


def manifest():
    data.PRIVATE = q.PRIVATE/'cache/GEMS_LV'
    assert q.sha(data.PRIVATE/'DONE.json') == u.GEMS
    hashes = read(data.PRIVATE/'DONE.json')['files']
    for k in ('groups.jsonl','index.jsonl'):
        assert q.sha(data.PRIVATE/k) == hashes[k]
    # The GEMS index joins only grouping and cache locators, never cycle targets.
    train = data.cohorts(NAME, images_only=True)['train']
    summary = data.summary({'train': train})['train']
    assert summary == dict(groups=162, cases=162, videos=324, split_sha=TRAIN_SHA)
    base_plan = q.V1/q.BASE[NAME]/'plan.json'
    assert q.sha(base_plan) == '72a3c4a2d98de2a6f0c1a8dbd2ddfe98fa40260a7b0b3696a514df7f7ce61206'
    assert summary == read(base_plan)['split']['train']
    assert len({r['path'].resolve() for r in train}) == 324
    return train


def protocol(train):
    origin = u.source(q.V1)
    assert origin['sha'] == q.SSL and origin['epoch'] == 400
    return dict(arm='G-Adapt', parent=origin, cache=u.GEMS, split=TRAIN_SHA,
                order=digest([r['key'] for r in train]), epochs=80, steps=480,
                batch=54, warm=8, lr=2e-5, seed=42, betas=[.9,.95], wd=.05,
                code=[q.sha(Path(m.__file__)) for m in (u, data, core, q, gems_stable,
                      cohort_detail, gems_biplane, sys.modules[u.active_clip_loss.__module__])]+[q.sha(SCRIPT)])


def schedule(epoch, step):
    i = (epoch-1)*6+step
    assert 0 <= i < 480
    return 2e-5*((i+1)/48 if i<48 else .5*(1+math.cos(math.pi*(i-48)/432)))


def exposure(rows, epoch):
    return [(i,*u.interval(len(rows[i][1]), i, epoch)) for b in u.batches(len(rows), epoch) for i in b]


def adapted_source(root):
    assert root == ROOT
    d = root/'adapt/result'
    plan = protocol(manifest())
    assert read(d/'plan.json') == plan
    lock = read(d/'DONE.json')
    assert lock['identity'] == digest(plan) and lock['epoch'] == 80
    assert lock['history'] == q.sha(d/'history.json')
    assert lock['sha'] == q.sha(root/'adapt/ckpt/epoch_0080.pt')
    assert [e['epoch'] for e in read(d/'history.json')] == list(range(1,81))
    return lock


def train_state(plan, device):
    net,_,_ = core.load_final_model(core.ZERO, {}, 42)
    assert core.file_hash(core.ZERO) == core.SHA
    assert net.forward_variant == 'mid_read' and net.read_after_block == 6
    assert net.token_grid == (8,14,14) and net.research_mask == 'tube' and net.norm_pix_loss
    assert net.mask_ratio == .9 and net.visible_spatial_tokens(0) == 19
    parent = plan['parent']
    net.load_state_dict(load(q.V1/'ssl/ckpt/epoch_0400.pt', parent['sha'], parent['identity'],400))
    net.to(device).train()
    return net, torch.optim.AdamW(net.parameters(), lr=plan['lr'], betas=tuple(plan['betas']), weight_decay=plan['wd'])


def restore(state, identity, micro, rows, net, opt):
    assert state['identity'] == identity and state['micro'] == micro
    history = state['history']
    assert 1 <= len(history) == state['epoch'] <= 80
    for i,e in enumerate(history,1):
        assert e['epoch'] == i and e['order'] == digest(exposure(rows,i))
    net.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    return history


def update(net,opt,batch,epoch,micro,j):
    opt.param_groups[0]['lr'] = schedule(epoch,j)
    return u.update(net,opt,batch,epoch,micro)


def smoke(rows,plan):
    path = ROOT/'smoke/adapt.json'
    if path.exists():
        cfg = read(path)
        assert cfg['identity'] == digest(plan) and cfg['micro'] in (18,9,6,3,1)
        return cfg['micro']
    path.parent.mkdir(exist_ok=True)
    panel = sorted(range(len(rows)), key=lambda i:-len(rows[i][1]))[:54]
    for micro in (18,9,6,3,1):
        net,opt = train_state(plan,'cuda')
        try:
            loss,norm = update(net,opt,u.prepare(rows,panel,1),1,micro,0)
            bind(path,dict(identity=digest(plan),micro=micro,loss=loss,norm=norm))
            return micro
        except torch.cuda.OutOfMemoryError:
            print('reduce micro',micro)
        finally:
            del net,opt
            torch.cuda.empty_cache()
    raise RuntimeError('TRAIN smoke exhausted memory')


def adapt(rows,plan,micro):
    d,c = ROOT/'adapt/result',ROOT/'adapt/ckpt'
    for p in (d,c):
        p.mkdir(parents=True,exist_ok=True)
    bind(d/'plan.json',plan)
    if (d/'DONE.json').exists():
        return adapted_source(ROOT)
    net,opt = train_state(plan,'cuda')
    resume = c/'resume.pt'
    identity = digest(plan)
    history = []
    if resume.exists():
        state = torch.load(resume,map_location='cpu',weights_only=False)
        history = restore(state,identity,micro,rows,net,opt)
        del state
    for epoch in range(len(history)+1,81):
        torch.manual_seed(42+epoch)
        start = time.monotonic()
        groups = u.batches(len(rows),epoch)
        assert list(map(len,groups)) == [54]*6
        info,loss = [],0.
        for j,batch in enumerate(u.stream(rows,groups,epoch,1)):
            value,norm = update(net,opt,batch,epoch,micro,j)
            info.extend(tuple(v[:3]) for v in batch[1])
            loss += value/6
        assert info == exposure(rows,epoch) and sorted(i for i,_,_ in info)==list(range(324))
        history.append(dict(epoch=epoch,loss=loss,steps=6,lr=schedule(epoch,5),grad=norm,
                            frames=sum(n for _,_,n in info),order=digest(info),seconds=time.monotonic()-start))
        print(history[-1],flush=True)
        if epoch%5==0:
            core.save(resume,dict(identity=identity,epoch=epoch,model=net.state_dict(),
                      optimizer=opt.state_dict(),micro=micro,history=history))
            core.save(d/'history.json',history)
    path = c/'epoch_0080.pt'
    core.save(path,dict(identity=identity,epoch=80,model=net.state_dict()))
    bind(d/'DONE.json',dict(identity=identity,epoch=80,sha=q.sha(path),history=q.sha(d/'history.json')))
    return adapted_source(ROOT)

def gate(new,old):
    return (old['fusion']-new['fusion'] >= .20-1e-12 and
            new['direct']-old['direct'] <= .10+1e-12 and
            new['native']-old['native'] >= -.0015-1e-12)


def upstream():
    sealed = read(PREV/'COMPLETE.json')
    assert set(sealed)==set(q.SNAPS)
    assert sealed['C-Equal']=='38c429ae0393a26bd6107fcf93d20ffd3b2a4296ae9372f6dc7eb376b0aaeebf'
    assert sealed['G-Contrast']=='8503b638c39bdddada64bcfd0bcfd5cfcfd2ca40ef0bdf96ff8a1dfa886879b6'
    assert q.sha(PREV/'queue.json')=='562d481624f8b76faa57829272c0303268f6f248f95228fb238efaf503e1ed02'
    complete,origin = q.baseline()
    assert complete==read(PREV/'queue.json')['v1']
    for name,h in sealed.items():
        parent = q.DEST if name=='C-Equal' else PREV
        directory = parent/name/'formal'
        receipt = read(parent/'receipts'/(name+'.json'))
        assert receipt['sha']==h==q.sha(parent/'receipts'/(name+'.tgz'))
        assert receipt['files']=={p.relative_to(directory).as_posix():q.sha(p) for p in directory.rglob('*.json')}
        q.verify(name,directory,origin)
    assert read(PREV/'G-Contrast/formal/DONE.json')['candidate'] is False
    return sealed


def downstream(origin):
    common = dict(unified=ROOT,source=ROOT/'base',private=q.PRIVATE)
    stable,detail,bi = (ROOT/k for k in ('stable','detail','bi'))
    def stage(module, dest, marker, **extra):
        for mode in ('smoke','run'):
            if mode=='smoke' and (dest/marker).exists():
                continue
            print(dest.name,mode,flush=True)
            module.run(argparse.Namespace(**common,**extra,mode=mode,dest=dest))
            assert (dest/marker).is_file()

    for check in (True,False):
        u.ft(ROOT,NAME,q.PRIVATE,check,adapted=True)
    base = ROOT/'base'/NAME
    parent = q.ft(base/'result',origin,21)
    assert read(base/'result/plan.json')['split']==read(q.V1/q.BASE[NAME]/'plan.json')['split']
    stage(gems_stable,stable,'smoke/result/DONE.json')
    sl = q.exit_lock(stable/'result','parent',parent,21)
    src = dict(original=parent,identity=sl['identity'],finetuning=sl)
    stage(cohort_detail,detail,'smoke/'+NAME+'/result/DONE.json',
          stable=stable,name=NAME,semantic=False,field=False,temporal=None)
    dl = q.exit_lock(detail/NAME/'result','source',src,21)
    if not (bi/'DONE.json').exists():
        stage(gems_biplane,bi,'smoke/smoke.json',stable=stable,detail=detail)
    assert read(bi/'plan.json')['exit_lock']==dl
    q.exit_lock(bi,'source',src,21)
    old = val_summary(q.V1,read(q.V1/q.BASE[NAME]/'VAL_LOCK.json'),False)
    new = val_summary(ROOT,parent,False)
    decision = dict(reference_val=old,val=new,candidate=gate(new,old))
    bind(ROOT/'decision.json',decision)
    print(decision)


def seal():
    files = {}
    for directory in ['adapt/result','base/GEMS_LV/result','stable/result','detail/GEMS_LV/result','bi']:
        for f in sorted((ROOT/directory).glob('*.json')):
            assert f.stem in ('plan','history','VAL_LOCK','DONE','val','test','training_counts') or (
                directory.startswith('base/') and f.stem.startswith('ft_') and f.stem[3:].isdigit())
            files[f.relative_to(ROOT).as_posix()] = q.sha(f)
    for k in ('decision.json','protocol.json'):
        files[k] = q.sha(ROOT/k)
    path = ROOT/'aggregate.tgz'
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        with tarfile.open(tmp,'w:gz') as tf:
            for k in files:
                tf.add(ROOT/k,arcname=k)
        tmp.replace(path)
    with tarfile.open(path) as tf:
        assert tf.getnames()==list(files)
        for item in tf:
            assert item.isfile() and hashlib.sha256(tf.extractfile(item).read()).hexdigest()==files[item.name]
    bind(ROOT/'COMPLETE.json',dict(files=files,sha=q.sha(path)))
    print('SEALED G-Adapt',q.sha(path))


def isolated():
    assert ROOT.resolve()==q.FS.resolve()/ROOT.name and not ROOT.is_symlink()
    if ROOT.exists():
        assert not any(p.is_symlink() for p in ROOT.rglob('*'))
        if any(ROOT.iterdir()):
            assert (ROOT/'protocol.json').is_file()


def run():
    import fcntl
    with q.LOCK.open('rb') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        parents = upstream()
        q.idle()
        isolated()
        train = manifest()
        plan = protocol(train)
        ROOT.mkdir(exist_ok=True)
        bind(ROOT/'protocol.json',dict(parents=parents,plan=plan))
        if (ROOT/'COMPLETE.json').exists():
            seal()
            return
        core.cv2.setNumThreads(1)
        if (ROOT/'adapt/result/DONE.json').exists():
            origin = adapted_source(ROOT)
        else:
            rows = [u.decode((NAME,r['path'])) for r in train]
            origin = adapt(rows,plan,smoke(rows,plan))
            del rows
            torch.cuda.empty_cache()
        downstream(origin)
        seal()


def preflight():
    isolated()
    train = manifest()
    plan = protocol(train)
    rows = [u.decode((NAME,r['path'])) for r in train]
    for epoch in range(1,81):
        assert len(exposure(rows,epoch)) == 324
    net,opt = train_state(plan,'cpu')
    assert not opt.state and not torch.cuda.is_initialized()
    assert (q.PRIVATE/'full.zip').is_file()
    print('CPU only',len(train),digest(plan),'upstream complete:',(PREV/'COMPLETE.json').exists())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','run'])
    if parser.parse_args().action=='preflight':
        preflight()
    else:
        run()
