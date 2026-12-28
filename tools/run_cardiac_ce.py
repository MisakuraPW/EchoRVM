"""CardiacNet FT only, with five-class supervision on annotated TRAIN frames."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import run_full_cohort as core
import torch

NAME = 'CardiacNet'
SSL = 'b1bf1a164aa618994b4a19f16f988b4228993814946756ce596b5738296d93cc'
OLD = '1e397e68672f45ddd14ce1137ed4a442056b7cae166b93b4d580ae29c6746733'


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def bind(path,plan):
    if path.exists():
        if json.loads(path.read_text())!=plan:
            raise ValueError('Run identity changed')
    else:
        core.save(path,plan)


def load(path,sha,identity,epoch):
    assert core.file_hash(path)==sha
    obj = torch.load(path,map_location='cpu',weights_only=False)
    assert obj['identity']==identity and obj['epoch']==epoch
    return obj['model']


@torch.no_grad()
def confusion(net,cases):
    net.eval()
    mat = torch.zeros(25,dtype=torch.long,device='cuda')
    pad = torch.zeros(5,dtype=torch.long,device='cuda')
    count = 0
    for case in cases:
        for r in case:
            if not r['masks']:
                continue
            _,_,logits,y = core.trajectory(net,r,0)
            pred = logits.argmax(1)
            mask = torch.ones_like(y,dtype=torch.bool)
            i,j,h,w = r['fit']
            mask[:,i:i+h,j:j+w] = False
            assert not y[mask].any()
            mat += torch.bincount((5*y.long()+pred).flatten(),minlength=25)
            pad += torch.bincount(pred[mask],minlength=5)
            count += len(y)
    m = mat.view(5,5).cpu()
    ratio = lambda a,b: float(a/b) if b else None
    return dict(frames=count,confusion=m.tolist(),padding=pad.tolist(),
                precision=ratio(m[2,2],m[:,2].sum()),recall=ratio(m[2,2],m[2].sum()),
                area_ratio=ratio(m[:,2].sum(),m[2].sum()),
                bg_to_2=ratio(m[0,2],m[0].sum()),pad_to_2=ratio(pad[2],pad.sum()))


def run(source,dest,smoke):
    assert __debug__ and core.file_hash(core.ZERO)==core.SHA
    core.cv2.setNumThreads(1)
    root = (dest/'smoke' if smoke else dest)/NAME
    result,ckpt = root/'result',root/'ckpt'
    assert source.resolve()!=root.resolve() and not (root/'ckpt/ssl_resume.pt').exists()
    for folder in (result,ckpt):
        folder.mkdir(exist_ok=True,parents=True)
    original = json.loads((source/'result/plan.json').read_text())
    splits = core.cohorts(NAME)
    assert not original['smoke'] and original['split']==core.summary(splits)
    plan = dict(original,smoke=smoke,ssl_source=SSL,variant='TRAIN annotated frames foreground Dice + .3 CE5',
                code=[core.file_hash(p) for p in (__file__,core.__file__)])
    bind(result/'plan.json',plan)
    if (result/'DONE.json').exists():
        return
    torch.manual_seed(42)
    net,_,_ = core.load_final_model(core.ZERO,{},42)
    net.load_state_dict(load(source/'ckpt/ssl_selected.pt',SSL,digest(original),400))
    net.cuda()
    torch.manual_seed(42)
    model = core.heads(net,NAME)
    train = core.cases(NAME,splits['train'])
    if smoke:
        train = [case for case in train if any(r['masks'] for r in case)][:4]
        assert len(train)==4
    val = train if smoke else core.cases(NAME,splits['val'])
    def prepare(cases):
        for case in cases:
            for r in case:
                r['pixels'] = core.video(r)
    prepare(train)
    if not smoke:
        prepare(val)
    ident = digest(plan)
    selected = core.train(model,train,val,root,smoke,ident,cardiac_ce=True)
    evidence = dict(identity=ident,pretraining=dict(epoch=400,sha=SSL),finetuning=selected)
    if not smoke:
        bind(result/'VAL_LOCK.json',evidence)
        records = [json.loads(p.read_text()) for p in sorted(result.glob('ft_*.json'))]
        peak = max(records,key=lambda r:r['val']['dice']['mean'])
        new = confusion(model,val)
        model.load_state_dict(load(source/'ckpt/ft_selected.pt',OLD,digest(original),19))
        old = confusion(model,val)
        assert [sum(row) for row in new['confusion']]==[sum(row) for row in old['confusion']]
        core.save(result/'diagnosis.json',dict(original=old,corrected=new,
                   best_dice_epoch=peak['epoch'],best_dice=peak['val']['dice']['mean']))
        model.load_state_dict(load(ckpt/'ft_selected.pt',selected['sha'],ident,selected['epoch']))
        test = core.cases(NAME,splits['test'])
        prepare(test)
        evidence['TEST'] = core.evaluate(model,test)
        print('TEST aggregate',evidence['TEST'])
    core.save(result/'DONE.json',evidence)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('source',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('mode',choices=['smoke','run'])
    args = cli.parse_args()
    run(args.source,args.dest,args.mode=='smoke')
