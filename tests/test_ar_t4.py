import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jm, ar_t1, ar_t4 as t4
from tools import run_ar_t4 as runner


class Grid(nn.Module):
    def stream_clip(self, x, state):
        z = x[:,::2,0,::8,::8].reshape(len(x),8,196,1)
        z = z*torch.linspace(-1,1,384)
        if state is not None:
            z = z+state
        return dict(features=z, frame_outputs=z.repeat_interleave(2,1),
                    final_state=z.mean((1,2),keepdim=True))


class Decoder(nn.Module):
    def forward(self, z, grid):
        fg = z[:,:,-1].reshape(len(z),14,14).repeat_interleave(8,1).repeat_interleave(8,2)
        return torch.stack((torch.zeros_like(fg),fg-.5),1)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.net = nn.Module()
        self.net.ef = TemporalEFReadout(384)
        self.net.ef.full_mass = True
        self.net.backbone = Grid()
        self.net.seg = Decoder()
        self.net.refiner = ar_jm.Refiner()
        self.net.eval().requires_grad_(False)
        self.heads = {k:t4.attach(self.net.ef,k) for k in t4.ARMS}

    def test_empty_flat_alignment_and_denominator(self):
        z = torch.randn(1,8,196,384)
        logits = torch.zeros(8,2,112,112)
        for f in [-1000.,.3,1000.]:
            logits[:,1].fill_(f)
            g,d = t4.pool(z,logits)
            self.assertTrue(torch.equal(g,z.mean(2)))
            for k in t4.ARMS:
                self.assertFalse(d[k].count_nonzero())
        logits[:,1].fill_(-1000.)
        logits[:,1,16:24,80:88] = 1000.
        g,d = t4.pool(z,logits)
        pos = 2*14+10
        torch.testing.assert_close(d['EInside'], (z[:,:,pos]-g)/2)
        weights = t4.grids(logits)
        self.assertEqual(weights['EContour'][0].count_nonzero(),9)
        for k,h in self.heads.items():
            self.assertTrue(torch.equal(t4.guided(h,g,d[k]),g))
            t4.guided(h,g,d[k]).sum().backward()
            self.assertGreater(h.channel_gate.grad.norm(),0)

    def test_dense_live_cached_and_reset(self):
        x = torch.rand(1,128,3,112,112)
        for h in self.heads.values():
            nn.init.normal_(h.channel_gate)
            h.eval().requires_grad_(False)
        report = runner.mirror(self.net,self.heads,x)
        self.assertEqual(report['reads'],5)
        self.assertTrue(report['zero_JR_bitwise'])
        s = runner.standalone(self.net,self.heads['EInside'])
        a = [s.push(c)[1] for c in x.split(16,1)]
        seg, out = s.flush(x[:,:7])
        self.assertIsNone(out)
        self.assertEqual(seg.size(1),7)
        s.reset()
        b = [s.push(c)[1] for c in x[:,:64].split(16,1)]
        self.assertTrue(torch.equal(a[3],b[3]))

    def test_shared_one_encoder_pass(self):
        batch = []
        for n in (79,96,80):
            x = torch.rand(n,3,112,112)
            video = torch.cat((x,x[-1:].expand((-n)%16,-1,-1,-1)))
            batch.append(dict(video=video,nframes=n,targets=(0,n-1)))
        for h in self.heads.values():
            nn.init.normal_(h.channel_gate)
        with patch.object(self.net.backbone,'stream_clip',wraps=self.net.backbone.stream_clip) as enc, \
                patch.object(self.net.seg,'forward',wraps=self.net.seg.forward) as dec:
            y,z = ar_t1.shared_batch(self.net,self.heads,batch,encode_heads=t4.encode_heads)
            self.assertEqual((enc.call_count,dec.call_count),(6,6))
        jr,seg = ar_jm.packed(self.net,batch)
        self.assertTrue(torch.equal(z,seg))
        for i,s in enumerate(batch):
            self.assertTrue(torch.equal(jr[i],y['JR'][i]))
            for name,h in self.heads.items():
                stream = runner.standalone(self.net,h)
                seq = [stream.push(c[None])[1] for c in s['video'][:s['nframes']//16*16].split(16)]
                torch.testing.assert_close(torch.cat(seq[3:]),y[name][i],atol=1e-4,rtol=0)

    def test_fit_and_resume_original_c0(self):
        parts = torch.randn(3,2,8,8,3,384)
        cache = dict(tokens=parts,target=torch.tensor([42.,57.,60.]),lengths=[4,8,5])
        original = copy.deepcopy(self.net.ef.state_dict())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            for name in t4.ARMS:
                def run():
                    return runner.fit(self.net,cache,cache,name,path,path,dict(smoke=True))
                lock = run()
                self.assertEqual(run(),lock)
                self.assertGreater(runner.load(self.net,name,path,lock).channel_gate.norm(),0)
            for k,v in self.net.ef.state_dict().items():
                self.assertTrue(torch.equal(original[k],v))
