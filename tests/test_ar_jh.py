import unittest

import torch

from research_pipeline import ar_jh as jh, ar_jf as jf


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.before)

    def test_signed_local_pair(self):
        # First source frame is odd. Last frame has no real partner.
        raw = torch.arange(6.).reshape(6,1,1,1)
        video = torch.cat([raw[1:],raw[-1:]])
        sample = dict(video=video,targets=(0,1,2,3,4),source_start=1)
        data = jh.paired_input([sample],video[:5,0])
        torch.testing.assert_close(data[:,1,0,0],torch.tensor([-.5,.5,-.5,.5,0.]))
        sample['video'][2:] = 1
        self.assertTrue(torch.equal(jh.paired_input([sample],video[:5,0])[:2],data[:2]))
        self.assertTrue((jh.paired_input([sample],video[:5,0])[2:,1]==0).all())

    def test_initialization_and_update(self):
        torch.manual_seed(42)
        old = jf.Refiner()
        torch.manual_seed(42)
        m = jh.PairRefiner()
        self.assertEqual(sum(p.numel() for p in m.parameters()),889)
        self.assertTrue(torch.equal(old.layers[0].weight,m.layers[0].weight[:,:3]))
        self.assertTrue((m.layers[0].weight[:,3]==0).all())
        x = torch.rand(2,16,3,112,112)
        logits = torch.randn(16,2,112,112)
        self.assertTrue(torch.equal(old.dense(x,logits),m.dense(x,logits)))
        opt = torch.optim.AdamW(m.parameters(),lr=.001)
        y = torch.randint(2,(4,112,112))
        batch = [dict(video=v,targets=(3,8),nframes=16,pad=0) for v in x]
        data = jh.paired_input(batch,jf.targets(batch,'cpu'))
        margin = (logits[:,1]-logits[:,0])[[1,4,9,12]]
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            jf.objective(m,data,margin,y).backward()
            opt.step()
        self.assertGreater(m.layers[0].weight.grad[:,3].norm().item(),0.)
        torch.testing.assert_close(m.dense(x,logits)[[3,8,19,24]],m(data,margin)[0])
        cache = data.view(2,1,2,2,112,112),margin.view(2,1,2,112,112),y.view(2,1,2,112,112)
        jf.update(m,opt,cache,torch.tensor([[0,0],[1,0]]),1)
        self.assertGreater(jf.validate(m,cache)['dice'],0.)

    def test_guard(self):
        perf = {k:dict(all_ms=[v]) for k,v in zip(('JM','JH','dual'),(80,84,130))}
        stats = dict(all=dict(delta_pp=.02,global_delta_pp=.01),ED=dict(delta_pp=.1),ES=dict(delta_pp=-.02))
        self.assertTrue(jh.accept(stats,perf))
        stats['ES']['delta_pp'] = -.02001
        self.assertFalse(jh.accept(stats,perf))
