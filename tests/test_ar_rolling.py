import unittest
import torch
from torch import nn
import numpy as np

from models.ef_readout import TemporalEFReadout
from research_pipeline.ar_rolling import streaming_loss,span
from research_pipeline.ar_rolling_query import QueryTask
from tools.run_ar_rolling import trajectory,compare
from tools.probe_ar_compact_cache import run_stream
from tools.ar_rolling_stats import compare_rows,paired
from tools.run_ar_early import choose_parent
from research_pipeline.ar_early import Early


class Small(nn.Module):
    frame_readout = 'repeat'
    memory_read_location = 'tokens'
    tubelet_size = 2

    def stream_clip(self,x,state):
        z = x.reshape(len(x),8,2,384).mean(2)
        if state is not None:
            z = z+state*.7
        f = z.unsqueeze(2)
        return dict(features=f,frame_outputs=f.repeat_interleave(2,1),final_state=z.mean(1,keepdim=True))


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.net = nn.Module()
        self.net.append_boundary = False
        self.net.head = TemporalEFReadout(384)
        self.net.backbone = Small()
        self.x = torch.randn(2,128,384)

    def test_ragged_patient_weights(self):
        rows = [dict(video=self.x[i%2,:n],target=torch.tensor(t))
                for i,(n,t) in enumerate([(64,50.),(128,31.),(80,80.),(96,20.),(112,69.)])]
        loss = streaming_loss(self.net,rows)
        oracle = torch.stack([(trajectory(self.net,r['video'][None])-r['target']).abs().mean()
                              for r in rows]).mean()
        torch.testing.assert_close(loss,oracle)
        loss.backward()
        self.assertGreater(self.net.head.project.weight.grad.norm().item(),0)
        self.assertEqual([span(n) for n in (64,79,80,127,128,255)],[64,64,80,112,128,128])
        with self.assertRaises(ValueError):
            span(63)

    def test_history_and_reset(self):
        self.x.requires_grad_()
        a,b = compare(self.net,self.x)
        self.assertEqual(a.shape,(2,5))
        torch.testing.assert_close(a[:1],trajectory(self.net,self.x[:1]))
        torch.testing.assert_close(a[:,:2],trajectory(self.net,self.x[:,:80]))
        a[0,-1].backward()
        self.assertGreater(self.x.grad[0,:16].norm().item(),0)
        self.assertEqual(self.x.grad[1].norm().item(),0)
        with self.assertRaises(ValueError):
            trajectory(self.net,self.x[:,:73])

    def test_compact(self):
        self.net.eval()
        x = self.x[:1]
        baseline,old = run_stream(self.net,x,False,True)
        new,size = run_stream(self.net,x,True,True)
        torch.testing.assert_close(new,baseline,rtol=0,atol=1e-4)
        self.assertEqual((old,size),(99840,9728))

    def test_state_query(self):
        self.net.exit_name,self.net.mode = 'final','finetune'
        rng = torch.get_rng_state()
        net = QueryTask(self.net).eval()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        x = self.x.requires_grad_()
        old = trajectory(self.net,x)
        new = trajectory(net,x)
        torch.testing.assert_close(old,new,atol=0,rtol=0)
        new[:,-1].sum().backward()
        self.assertGreater(net.query.weight.grad.norm().item(),0)
        with torch.no_grad():
            net.query.weight.normal_(0,.02)
        net.audit = {}
        y = trajectory(net,x)
        self.assertFalse(torch.allclose(old,y))
        self.assertEqual(net.take_audit()['128']['n'],2)
        torch.testing.assert_close(y,run_stream(net,x,True,True)[0],atol=1e-4,rtol=0)
        torch.testing.assert_close(y[:,0],net([dict(video=v[:64],prefix_frames=0) for v in x])*100)
        for t in (64,80,96,112,128):
            torch.testing.assert_close(y[:,:t//16-3],trajectory(net,x[:,:t]))
        rows = [dict(video=x[0,:80],target=torch.tensor(30.)),dict(video=x[1],target=torch.tensor(66.))]
        target = ((y[0,:2]-30).abs().mean()+(y[1]-66).abs().mean())/2
        torch.testing.assert_close(streaming_loss(net,rows),target)

    def test_pairing(self):
        np.testing.assert_allclose(paired(np.arange(10)+3,np.arange(10))[0,2:],[3]*3)
        row = dict(case='a',target=30,horizon=128)
        for k in range(5):
            row[f'continuous_{64+16*k}'] = 30+(-1)**k
            row[f'reset_{64+16*k}'] = 30
        table = {r['metric']:r for r in compare_rows([row],[row])}
        self.assertAlmostEqual(table['mean5_mae']['delta'],.2)
        self.assertAlmostEqual(table['instant_2_5_mae']['delta'],1.)
        self.assertAlmostEqual(table['cancellation5']['delta'],.8)
        with self.assertRaises(ValueError):
            compare_rows([row],[dict(row,case='b')])

    def test_early(self):
        self.net.exit_name,self.net.mode = 'final','finetune'
        query = QueryTask(self.net)
        with torch.no_grad():
            query.query.weight.normal_(0,.015)
        for net in (self.net,query):
            x = self.x.clone().requires_grad_()
            calls = []
            handle = net.head.project.register_forward_pre_hook(lambda m,args:calls.append(args[0].size(1)))
            y = trajectory(net,x,early=True)
            handle.remove()
            self.assertEqual(calls,[32,48,64,64,64,64,64])
            torch.testing.assert_close(y[:,2:],trajectory(net,x))
            for t in (32,48):
                torch.testing.assert_close(y[:,:t//16-1],trajectory(net,x[:,:t],early=True))
                grad = torch.autograd.grad(y[:,t//16-2].sum(),x,retain_graph=True)[0]
                self.assertEqual(grad[:,t:].count_nonzero().item(),0)
                self.assertGreater(grad[:,:16].norm().item(),0)
            rows = [dict(video=x[0,:64],target=torch.tensor(33.)),dict(video=x[1],target=torch.tensor(80.))]
            err = (y-y.new_tensor([[33.],[80.]])).abs()
            expected = .25*err[:,:2].mean()+.375*(err[0,2]+err[1,2:].mean())
            torch.testing.assert_close(streaming_loss(net,rows,early=True),expected)
            with self.assertRaises(ValueError):
                trajectory(net,x[:,:16],early=True)

    def test_score(self):
        exp = Early(self.net,None,None,'ef',{})
        row = dict(patient='x',prediction=61.,target=60.)
        row.update({f'read{k}':62. for k in range(32,129,16)})
        score,metrics,_ = exp.reduce_evaluation([row])
        self.assertAlmostEqual(score,1.25)
        self.assertEqual(metrics['instant_2_5'],2.)
        self.assertEqual(metrics['mae_pp'],1.)

    def test_parent_gate(self):
        def report(k,five=4.,updates=4.,first=4.,single=4.):
            vals = dict(mae_first_five=five,mae_instant_2_5=updates,mae_by_read=[first])
            return {k:{'128':{'continuous':vals}},'standard':{'single':{k:{'mae_pp':single}}}}
        for expected,args in [('B1',{}),('B2Q',dict(five=3.95,first=4.05)),
                              ('B2Q',dict(updates=3.94)),('B1',dict(five=3.92,single=4.051)),
                              ('B1',dict(five=3.93,updates=4.06))]:
            self.assertEqual(choose_parent(report('B1'),report('B2Q',**args))['parent'],expected)


if __name__=='__main__':
    unittest.main()
