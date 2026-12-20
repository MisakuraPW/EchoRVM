import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_t3 as t3, ar_je
from tools import run_ar_t3 as runner


def sample(i, n=128, pair=(3,30)):
    return dict(patient=str(i), ef=50., frames=n, traces=[dict(frame=f) for f in pair])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(27)
        self.head = TemporalEFReadout(384)
        self.aux = t3.predictor()

    def test_split_and_whitelist_before_volume_parse(self):
        text = ('FileName,Split,EDV,ESV\n0.avi,TRAIN,120,60\n'
                'other,TRAIN,invalid,invalid\n1,VAL,invalid,invalid\n2,TEST,invalid,invalid\n')
        with patch.object(Path, 'open', return_value=io.StringIO(text)):
            self.assertEqual(t3.training_sizes('toy',[sample(0)]), {'0': (120.,60.)})
        with patch.object(Path, 'open', return_value=io.StringIO(text)):
            with self.assertRaises(ValueError):
                t3.training_sizes('toy',[sample(0),sample(1)])

    def test_real_endpoints_only(self):
        cases = [sample(0),sample(1,79,(0,64)),sample(2,207,(2,192)),sample(3,128,(4,5)),sample(4,64,())]
        sizes = {c['patient']:(100.,50.) for c in cases}
        info = t3.supervision(cases,sizes)
        self.assertEqual(info['frames'].tolist(),[[3,30]]+[[-1,-1]]*4)
        self.assertEqual(info['audit']['reasons']['paired'],1)
        with self.assertRaises(ValueError):
            t3.supervision([sample(0,64,(0,64))],sizes)

    def test_gradients_symmetric_and_full_denominator(self):
        x = torch.rand(2,8,16,384,requires_grad=True)
        y = torch.tensor([42.,58.])
        scale = torch.tensor([.1,.2])
        f = torch.tensor([[8,77],[-1,-1]])
        a,b,n = t3.auxiliary(self.head,self.aux,x,[8,4],y,f,scale)
        self.assertEqual(n,1)
        self.assertTrue(torch.isfinite(a+b))
        for v in (a,b):
            grad,aux,dx = torch.autograd.grad(v,(self.head.project.weight,self.aux.weight,x),retain_graph=True)
            self.assertGreater(grad.norm(),0)
            self.assertGreater(aux.norm(),0)
            self.assertEqual(dx[1].count_nonzero(),0)
            self.assertEqual(dx[0].flatten(0,1).norm(dim=1).nonzero().flatten().tolist(),[8,77])
        l,r,_ = t3.auxiliary(self.head,self.aux,x[:1],[8],y[:1],f[:1].flip(1),scale[:1])
        torch.testing.assert_close(l,a*2)
        torch.testing.assert_close(r,b*2)
        with self.assertRaises(ValueError):
            t3.auxiliary(self.head,self.aux,x,[8,4],y,torch.tensor([[0,1],[4,64]]))

    def test_empty_still_trains_and_span_has_no_scale(self):
        cache = dict(tokens=torch.randn(2,2,5,16,384), lengths=[5,4], target=torch.tensor([52.,62.]))
        ids,phase = torch.arange(2),torch.tensor([1,0])
        info = dict(frames=torch.full((2,2),-1))
        loss,_,n = t3.objective(self.head,self.aux,cache,info,ids,phase,'Espan')
        self.assertEqual(n,0)
        expected = ar_je.patient_loss(self.head,cache['tokens'][ids,phase],[5,4],cache['target'],'all')
        torch.testing.assert_close(loss,expected)
        loss.backward()
        self.assertGreater(self.head.project.weight.grad.norm(),0)
        info['frames'][1] = torch.tensor([1,5])
        a,_,_ = t3.objective(self.head,self.aux,cache,info,ids,phase,'Espan')
        b,terms,_ = t3.objective(self.head,self.aux,cache,dict(info,size=torch.ones(2)),ids,phase,'Esize')
        torch.testing.assert_close(a+.2*terms[2],b)

    def test_resume_strips_auxiliary_and_replays(self):
        n = 5
        net = nn.Module()
        net.ef = self.head.eval().requires_grad_(False)
        cases = [sample(i) for i in range(n)]
        info = t3.supervision(cases,{c['patient']:(100.,50.) for c in cases})
        cache = dict(tokens=torch.randn(n,2,8,16,384), lengths=[8]*n, target=torch.full((n,),50.))
        p = dict(smoke=False)
        before = runner.je.signature(net)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            for arm in t3.ARMS:
                def run():
                    return runner.fit(net,cache,cache,info,arm,path,path,p)
                real_save = runner.atomic_torch_save
                def interrupt(obj, out):
                    real_save(obj, out)
                    raise InterruptedError()
                with patch.object(runner,'atomic_torch_save',side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        run()
                first = torch.load(path/(arm+'_last.pt'),weights_only=False)
                self.assertIn('aux',first)
                with patch.object(runner.je,'metrics',return_value=dict(M=first['best']['M'])):
                    lock = run()
                self.assertEqual(lock['epochs'],6)
                self.assertEqual(lock['epoch'],1)
                restored = runner.base.load_head(net,arm,path,lock)
                self.assertTrue(restored.full_mass)
                self.assertEqual(set(restored.state_dict()),set(net.ef.state_dict()))
                for k,v in restored.state_dict().items():
                    torch.testing.assert_close(v,first['best']['head'][k],rtol=0,atol=0)
                self.assertEqual(runner.je.signature(net),before)

    def test_direct_increment_is_paired_and_test_rows_not_exported(self):
        records = [(str(i),n,50.,{k:[a]*(n//16-3) for k,a in zip(('JR',*t3.ARMS),(55.,54.,53.))})
                   for i,n in enumerate([65,128,192])]
        full,groups,table = runner.base.assemble(records,False,t3.ARMS,True)
        self.assertEqual(table,[])
        self.assertEqual(full['Esize-Espan']['all']['paired_mae_delta_lo_hi']['Esize_minus_Espan_instant'][0],-1.)
        self.assertEqual(groups['128']['all']['paired_delta_lo_hi']['Esize-Espan']['M'][0],-1.)
