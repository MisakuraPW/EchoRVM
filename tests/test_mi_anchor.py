import copy
import sys
import runpy
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch,MagicMock
import torch
from torch import nn
from tools import mi_anchor as a


def network():
    torch.manual_seed(42)
    base = nn.ModuleDict({'read':nn.Linear(3,2),'write':nn.Linear(2,2),'decoder':nn.Linear(2,2)})
    base.register_buffer('state',torch.tensor(4.))
    return nn.ModuleDict({'backbone':base,'head':nn.Linear(2,1)})


def loss(model,*args,**kwargs):
    b=model['backbone']
    x=b['write'](b['read'](torch.ones(1,3)))
    return nn.functional.binary_cross_entropy_with_logits(model['head'](x),torch.ones(1,1))


class TestAnchor(unittest.TestCase):
    def test_smoke_disk_identity_and_resume(self):
        mi=a.mi
        splits={s:[dict(key=str(i),group=str(i),cls={mi.TASK:i%2}) for i in range(n)]
                for s,n in zip(mi.data.SPLITS,(579,68,74))}
        def cases(_,rows):
            self.assertIs(rows,splits['train'])
            return [[r] for r in rows]
        with tempfile.TemporaryDirectory() as tmp,warnings.catch_warnings(),patch('builtins.print'), \
             patch.multiple(mi,source=lambda _:dict(sha='fake',identity='fixture'),load=lambda *args:{}), \
             patch.object(mi,'initialize',return_value={}) as init, \
             patch.multiple(mi.data,cohorts=lambda _:splits,video=lambda r:None), \
             patch.multiple(mi.core,load_final_model=lambda *args:(nn.Identity(),None,None),
                            file_hash=lambda _:mi.core.SHA,heads=lambda *args:network(),
                            cases=cases,example=loss,evaluate=lambda *args:dict(joint_loss=dict(mean=1))), \
             patch.object(torch.cuda,'max_memory_allocated',return_value=0):
            warnings.simplefilter('ignore')
            root=Path(tmp)/'source'
            (root/'ssl/result').mkdir(parents=True)
            mi.core.save(root/'ssl/result/plan.json',dict(split={
                mi.NAME:mi.digest([r['key'] for r in splits['train']])}))
            for arm,cls in [('MI-Anchor',a.Anchor),('MI-LPFT',None)]:
                dest=Path(tmp)/arm
                d=dest/'smoke/result'
                mi.run(root,dest,True,anchor_cls=cls)
                plan=mi.read(d/'plan.json')
                self.assertEqual(plan['arm'],arm)
                self.assertEqual(len(plan['code']),4 if cls else 3)
                self.assertEqual(plan['train_only'],cls.protocol() if cls else
                                 'case mean, center, RMS row norm, L2 C=1, intercept')
                done=(d/'DONE.json').read_bytes()
                state=torch.load(dest/'smoke/ckpt/ft_resume.pt',map_location='cpu',weights_only=False)
                self.assertEqual(state['identity'],mi.digest(plan))
                self.assertEqual(mi.read(d/'DONE.json')['identity'],state['identity'])
                self.assertEqual('anchor' in state,bool(cls))
                (d/'DONE.json').unlink()
                mi.run(root,dest,True,anchor_cls=cls)
                self.assertEqual((d/'DONE.json').read_bytes(),done)
                with patch.object(mi.core,'train',side_effect=AssertionError):
                    mi.run(root,dest,True,anchor_cls=cls)
                with self.assertRaises(ValueError):
                    mi.run(root,dest,True,anchor_cls=None if cls else a.Anchor)
            init.assert_called_once()

    def test_step(self):
        model=network()
        b=model['backbone']
        anchor=a.Anchor(b,16)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-5)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            y=loss(model)
        y.backward()
        opt.step()
        with torch.no_grad():
            b['decoder'].weight.add_(1)
            b.state.add_(1)
        before=copy.deepcopy(model.state_dict())
        moments=copy.deepcopy(opt.state_dict())
        anchor.pull()
        for k,p in model.state_dict().items():
            if k.startswith(('backbone.read','backbone.write')):
                p0=anchor.weights[k[9:]][1]
                expected=(a.RHO*before[k].double()+(1-a.RHO)*p0.double()).float()
                torch.testing.assert_close(p,expected,atol=1e-7,rtol=0)
            else:
                self.assertTrue(torch.equal(p,before[k]))
        torch.testing.assert_close(opt.state_dict(),moments)
        self.assertAlmostEqual(a.RHO**111,.5)
        self.assertEqual(anchor.report(1)['tensors'],4)

    def test_resume_and_disable(self):
        def run(path,enabled):
            model=network()
            anchor=a.Anchor(model['backbone'],17) if enabled else None
            (path/'ckpt').mkdir(parents=True,exist_ok=True)
            (path/'result').mkdir(exist_ok=True)
            a.u.core.train(model,list(range(17)),[0],path,False,'test',anchor=anchor)
            return torch.load(path/'ckpt/ft_resume.pt',map_location='cpu',weights_only=False)
        with tempfile.TemporaryDirectory() as temp, warnings.catch_warnings(), patch('builtins.print'), \
             patch.object(a.u.core,'example',loss),patch.object(a.u.core,'evaluate',return_value={'joint_loss':{'mean':1}}), \
             patch.object(torch.cuda,'max_memory_allocated',return_value=0):
            warnings.simplefilter('ignore')
            p=Path(temp)
            ref=run(p/'ref',True)
            save=a.u.core.save
            def interrupt(path,state):
                save(path,state)
                if path.name=='ft_resume.pt' and state['epoch']==3:
                    raise InterruptedError()
            with patch.object(a.u.core,'save',interrupt), self.assertRaises(InterruptedError):
                run(p/'restart',True)
            resumed=run(p/'restart',True)
            for k in ('model','optimizer'):
                torch.testing.assert_close(ref[k],resumed[k],rtol=0,atol=0)
            for k in ref.keys()-{'model','optimizer'}:
                self.assertEqual(ref[k],resumed[k])
            self.assertEqual(resumed['anchor']['total'],22)
            plain=run(p/'plain',False)
            self.assertNotIn('anchor',plain)
            net=network()
            opt=torch.optim.AdamW(net.parameters(),lr=3e-5,weight_decay=.01)
            for _ in range(11):
                for n in (16,1):
                    opt.zero_grad(set_to_none=True)
                    for i in range(n):
                        (loss(net)/n).backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
            torch.testing.assert_close(plain['model'],net.state_dict(),atol=0,rtol=0)
            self.assertFalse(torch.equal(ref['model']['backbone.read.weight'],plain['model']['backbone.read.weight']))

    def test_no_pull_bad_ref_and_gate(self):
        m=network()
        anchor=a.Anchor(m['backbone'],579)
        self.assertEqual(anchor.steps,37)
        with self.assertRaises(AssertionError):
            anchor.pull()
        with self.assertRaises(AssertionError):
            anchor.restore(dict(origin='wrong'),1)
        old=dict(acc=.7,auc=.7,bce=.6)
        self.assertTrue(a.Anchor.qualifies(dict(acc=.7-1/68,auc=.72,bce=.61),old))
        self.assertFalse(a.Anchor.qualifies(dict(acc=.7-2/68,auc=.72,bce=.61),old))

    def test_guard(self):
        modules={'fcntl':MagicMock()} if sys.platform=='win32' else {}
        with tempfile.TemporaryDirectory() as t,patch.dict(sys.modules,modules):
            p=Path(t)
            (p/'lock').touch()
            with patch.object(a.q,'FS',p),patch.object(a.q,'LOCK',p/'lock'),patch.object(sys,'argv',['tools/mi_anchor.py','run']):
                with self.assertRaises(FileNotFoundError):
                    runpy.run_path(sys.argv[0],run_name='__main__')
            self.assertEqual([p/'lock'],list(p.iterdir()))
