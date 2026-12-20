import unittest
import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jalign as ja,ar_jo as jo,ar_jf,ar_je
from research_pipeline.ar_natural_seg import pad_tail


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(16,384)

    def stream_clip(self,x,state):
        z = self.conv(x.reshape(len(x),8,2,16).mean(2))
        if state is not None:
            z = z+state
        z = z[:, :, None]
        return dict(final_state=z.mean(1),features=z,frame_outputs=z.repeat_interleave(2,1))


class Head(nn.Linear):
    def forward(self,x,grid):
        return super().forward(x).reshape(len(x),2,4,4)


def sample(n,ts,y=None):
    return dict(video=pad_tail(torch.rand(n,1,4,4),(-n)%16),nframes=n,pad=(-n)%16,
                targets=ts,ef=y,mask=torch.randint(0,2,(len(ts),4,4)))


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.net = nn.Module()
        self.net.backbone = Encoder()
        self.net.seg = Head(384,32)
        self.net.ef = TemporalEFReadout(384)
        self.net.refiner = ar_jf.Refiner()
        self.batch = [sample(37,(1,36)),sample(79,(),50.),sample(207,(12,206),42.),sample(128,(2,3),62.)]

    def test_origin(self):
        for n in (15,64,65,79,127,128,137,191,192,209,500):
            for epoch in range(6):
                ts = (min(14,n-2),n-1)
                s = jo.shifted('a',n,ts,n>=64,epoch,12)
                times,real,pad = jo.span(n,ts,n>=64,s,True,12)
                self.assertEqual([s+t for t in times],list(ts))
                self.assertEqual(real+s,n)
                self.assertEqual((real+pad)%16,0)
                self.assertEqual(jo.count(real,n>=64,12),max(0,min(12,n//16)-3))
        self.assertEqual(jo.span(300,(18,83),True,5,True,12)[1],192)
        self.assertEqual(jo.span(300,(18,83),True,5,True)[1],128)

    def test_gradient_and_packing(self):
        net = self.net
        trace = ja.FullMass(True)
        y,z = ja.stream(net,self.batch,trace,recompute=True)
        self.assertEqual([len(v) if v is not None else 0 for v in y],[0,1,9,5])
        g = torch.autograd.grad(y[2][4],trace.trace[0],retain_graph=True)[0]
        self.assertTrue(g[0,:16].norm()>0)
        self.assertEqual(float(g[1:].norm()),0.)
        den = (4,3,3)
        terms = ja.pieces(net,self.batch,y,z)
        self.assertIsNone(torch.autograd.grad(terms[-1],z,allow_unused=True,retain_graph=True)[0])
        loss = ja.combine(self.batch,terms,den)
        separate = []
        for i,s in enumerate(self.batch):
            a,b = ja.stream(net,[s])
            if y[i] is not None:
                torch.testing.assert_close(y[i],a[0],rtol=2e-5,atol=1e-4)
            separate.append(ja.combine([s],ja.pieces(net,[s],a,b),den))
        torch.testing.assert_close(loss,sum(separate)/4)
        loss.backward()
        for part in (net.backbone,net.seg,net.ef,net.refiner):
            self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in part.parameters()))

    def test_reader_and_threshold(self):
        reader = ja.FullMass()
        online = ar_je.Online(self.net.ef,'all')
        for clip in range(12):
            x = torch.randn(2,16,384)
            value = online.push(x)
            if clip>=3:
                actual = reader(self.net.ef,torch.cat(tuple(online.fifo),1),[1,0])
                torch.testing.assert_close(actual,value)
        d = dict(first=.05,last_real=-.04,instant=.01)
        self.assertTrue(ja.accept(d,.01,.1,-.03,0)['candidate'])
        self.assertFalse(ja.accept(d,.011,.1,-.03,0)['candidate'])
        self.assertTrue(ja.accept(d,.02,.1,.08,-.03)['candidate'])
        self.assertFalse(ja.accept(d,.02,.101,.08,-.03)['candidate'])
