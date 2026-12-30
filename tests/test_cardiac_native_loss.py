import copy
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch,MagicMock

import numpy as np
import torch
import torch.nn.functional as F
from tools import cardiac_native_loss as c
from tools import cohort_detail as d


class Dummy(torch.nn.Module):
    semantic=True
    def forward(self,x,z):
        return z


class NativeTests(unittest.TestCase):
    def test_asymmetric_flip_and_equal_groups(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        items=[]
        for n,h,w in [(2,66,51),(1,112,78),(1,70,50)]:
            masks=[np.zeros((h,w),np.uint8) for _ in range(n)]
            for j,m in enumerate(masks):
                m[1:50,4:40]=1+j
            fit=(0,2,224,219)
            y=torch.tensor(np.stack([d.target(m,fit) for m in masks]))
            z=torch.randn(n,5,224,224,requires_grad=True)
            items.append((torch.rand(n,224,224),None,y,fit,masks,z))
        groups=[items[:2],items[2:]]
        def calc(layer):
            with patch.object(d.random,'random',side_effect=[.2,.6,.1]) as draws:
                value=d.loss(layer,groups)
                self.assertEqual(draws.call_count,3)
                return value
        layer=Dummy()
        before=calc(layer)
        layer.native_loss=True
        after=calc(layer)
        expected=0
        for item,coef in zip(items,[.25,.25,.5]):
            _,_,y,_,m,z=item
            out=F.interpolate(z[:,:,:,2:221],size=m[0].shape,mode='bilinear',align_corners=False)
            expected+=coef*d.frame_loss(out,torch.tensor(np.stack(m)).long()).mean()
        torch.testing.assert_close(2*after-before,expected)
        actual=torch.autograd.grad(2*after-before,[r[-1] for r in items])
        ref=torch.autograd.grad(expected,[r[-1] for r in items])
        for a,b in zip(actual,ref):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-9)
            self.assertGreater(a.norm().item(),0)
            self.assertTrue(torch.isfinite(a).all())
        self.assertIsNone(d.native_for_scoring({1:'x'},[1],[0],'train',False))
        self.assertEqual(d.native_for_scoring({1:'x',5:'y'},[1,5],[1],'train',False,True),['y'])

    def test_smoke_uses_locked_parent_and_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=c.arguments('smoke')
            args.dest=Path(tmp)/'out'
            args.source=Path(tmp)/'parent'
            source=args.source/c.NAME/'result'
            source.mkdir(parents=True)
            parent=dict(smoke=False,arm='C-Deploy',unified={},cardiac_ce=True,
                        selection=dict(enabled=True,window=dict(epoch=16)),split={})
            lock=dict(identity=d.digest(parent),pretraining={},finetuning=dict(epoch=16,sha=c.FT))
            d.core.save(source/'plan.json',parent)
            d.core.save(source/'VAL_LOCK.json',lock)
            def fit(layer,*rest):
                self.assertTrue(layer.native_loss)
                d.core.save(rest[2]/'history.json',[])
                return dict(sha='fake',epoch=1,dice=.75,identity=rest[4])
            report=dict(grid224=dict(detail=dict(dice=.75)))
            with patch.object(c.u,'source',return_value={}), \
                 patch.multiple(d.data,cohorts=lambda _:dict(train=[]),summary=lambda _:{}), \
                 patch.multiple(d.core,heads=lambda net,name:net,load_final_model=lambda *a:(Dummy(),None,None)), \
                 patch.object(d.spatial_exit,'SpatialExit',return_value=Dummy()), \
                 patch.object(torch.nn.Module,'cuda',lambda self:self), \
                 patch.multiple(d,load=lambda *a:{},fit=fit,report=lambda *a:report), \
                 patch.object(d,'extract',return_value=([],{},[])) as extract:
                d.run(args)
                d.run(args)
                extract.assert_called_once()
                self.assertEqual(extract.call_args.args[4:6],(True,'train'))
                self.assertTrue(extract.call_args.args[-1])
            folder=args.dest/'smoke'/c.NAME/'result'
            plan=c.q.read(folder/'plan.json')
            self.assertEqual(plan['native_loss'],args.native_loss)
            self.assertEqual(c.q.read(folder/'VAL_LOCK.json')['identity'],d.digest(plan))
            self.assertFalse((folder/'test.json').exists())

    def test_gate(self):
        old={k:{'detail':dict(dice=.89,padding=[100,0,0,0,0])}
             for k in ('grid224','native','complete224','complete_native')}
        old.update(counts={},online=dict(equal_outputs=70))
        new=copy.deepcopy(old)
        self.assertFalse(c.decision(new,old)['candidate'])
        new['complete_native']['detail']['dice']=.892
        self.assertTrue(c.decision(new,old)['candidate'])
        new['grid224']['detail']['padding'][2]=1
        self.assertFalse(c.decision(new,old)['candidate'])
        new['online']['equal_outputs']=69
        with self.assertRaises(AssertionError):
            c.decision(new,old)

    def test_cli_guard(self):
        modules={'fcntl':MagicMock()} if sys.platform=='win32' else {}
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,modules):
            p=Path(tmp)
            (p/'lock').touch()
            with patch.object(c.q,'FS',p),patch.object(c.q,'LOCK',p/'lock'),patch.object(sys,'argv',['tools/cardiac_native_loss.py','run']):
                with self.assertRaises(FileNotFoundError):
                    runpy.run_path(sys.argv[0],run_name='__main__')
            self.assertEqual([p/'lock'],list(p.iterdir()))
            with patch.object(c,'ROOT',p/'a'),patch.object(c.q,'FS',p):
                c.isolated()
                (p/'a').mkdir()
                (p/'a/stale').touch()
                with self.assertRaises(AssertionError):
                    c.isolated()
        with patch.object(c.q,'sha',return_value='invalid'):
            with self.assertRaises(AssertionError):
                c.sources()
        args=c.arguments('smoke')
        self.assertTrue(args.semantic and args.native_loss and args.equal_source)
        self.assertFalse(args.field or args.temporal or args.unified)
