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


if __name__=='__main__':
    unittest.main()
