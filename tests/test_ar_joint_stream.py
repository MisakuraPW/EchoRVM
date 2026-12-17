import unittest
import torch
from torch import nn

from research_pipeline.ar_joint_stream import extent,forward,parts,scaled,rows_for,score,JointStream
from research_pipeline.ar_natural_seg import pad_tail
from models.ef_readout import TemporalEFReadout


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(.4))
        self.calls = 0

    def stream_clip(self,x,state):
        self.calls += len(x)
        z = x.reshape(len(x),8,2,1,4).mean(2)
        if state is not None:
            z = z+self.p*state[:,None]
        return dict(features=z,frame_outputs=z.repeat_interleave(2,1),final_state=z.mean(1))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(.4))

    def forward(self,x,grid):
        y = self.p*x.reshape(len(x),2,2)
        return torch.stack([y,-y],1)


def sample(i,n,ts,ef=None):
    return dict(video=pad_tail(torch.randn(n,1,2,2),(-n)%16),nframes=n,pad=(-n)%16,
                patient=str(i),sample_id=str(i),fps=50.,ef=ef,targets=ts,mask=torch.randint(0,2,(len(ts),2,2)))


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)
        self.net = nn.Module()
        self.net.backbone = Tiny()
        self.net.ef = TemporalEFReadout(4)
        self.net.seg = Decoder()
        self.rows = [sample(0,31,(1,30)),sample(1,65,(),50.),sample(2,128,(68,69),40.)]

    def test_extent(self):
        self.assertEqual(extent(77,(75,),True,True),(77,3))
        self.assertEqual(extent(256,(6,48),True,True),(128,0))
        self.assertEqual(extent(204,(6,146),True,True),(160,0))
        self.assertEqual(extent(220,(6,48),True,False),(220,4))
        self.assertEqual(extent(112,(),True,True),(112,0))
        with self.assertRaises(ValueError):
            extent(63,(50,),True,True)

    def test_stream(self):
        pred,z = forward(self.net,self.rows,dense=True)
        self.assertEqual(self.net.backbone.calls,15)
        self.assertIsNone(pred[0])
        self.assertEqual(len(pred[1]),1)
        self.assertEqual(len(pred[2]),5)
        self.assertEqual(len(rows_for(self.rows,pred,z)),6)
        torch.testing.assert_close(z[2],z[3])
        for i,r in enumerate(self.rows):
            y,a = forward(self.net,[r])
            if y[0] is not None:
                torch.testing.assert_close(y[0],pred[i])
            if a is not None:
                torch.testing.assert_close(a,z[:2] if i==0 else z[2:])
        self.rows[1]['video'][64:] = 100.
        self.rows[2]['video'][64:] = 200.
        new,_ = forward(self.net,self.rows,dense=True)
        torch.testing.assert_close(new[1],pred[1])
        torch.testing.assert_close(new[2][:1],pred[2][:1])

    def test_denominator(self):
        self.rows[2]['video'].requires_grad_()
        def loss(micro,recompute):
            pieces = parts(micro,*forward(self.net,micro,recompute=recompute))
            return scaled(micro,pieces,(3,2,2))*len(micro)/3
        full = loss(self.rows,False)
        partial = sum(loss([r],True) for r in self.rows)
        torch.testing.assert_close(full,partial)
        grads = [torch.autograd.grad(l,[self.net.backbone.p,self.rows[2]['video']]) for l in (full,partial)]
        torch.testing.assert_close(grads[0],grads[1])
        self.assertGreater(grads[0][1][:16].norm().item(),0)
        for l in parts(self.rows,*forward(self.net,self.rows)):
            self.assertGreater(torch.autograd.grad(l,self.net.backbone.p,retain_graph=True)[0].abs().item(),0)

    def test_schedule(self):
        exp = JointStream(self.net,None,None,'joint',{})
        opt = torch.optim.AdamW(exp.optimizer_groups())
        self.assertEqual([g['lr'] for g in opt.param_groups],[1e-5,3e-5])
        self.assertAlmostEqual(score(3.85,.929,dict(instant=3.8,dice=.93)),1.)
        self.assertAlmostEqual(score(3.7,.925,dict(instant=3.8,dice=.93)),5.)


if __name__=='__main__':
    unittest.main()
