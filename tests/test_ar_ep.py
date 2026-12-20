import copy
from types import SimpleNamespace
import unittest

import torch

from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline import ar_ep as ep
from research_pipeline.mae_execution import active_clip_loss


class Predictive(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        self.model = ForwardTemporalMAE(img_size=16,patch_size=8,local_frames=16,clip_count=4,
               embed_dim=24,depth=2,num_heads=4,decoder_embed_dim=24,decoder_depth=1,
               decoder_num_heads=4,in_chans=3,tubelet_size=2,mask_ratio=.5,core_depth=1,
               memory_mode='global',frame_readout='repeat',reconstruction_recent_frames=64,
               norm_pix_loss=True,research_mask='tube',forward_variant='mid_read',read_after_block=1)
        self.teacher = copy.deepcopy(self.model).eval().requires_grad_(False)
        ep.add_head(self.model)
        self.data = [dict(video=torch.rand(n,3,16,16),record_index=i)
                     for i,n in enumerate((16,64,32,48))]

    def run_ep(self,samples,trace=None):
        return ep.trajectory(self.model,self.teacher,samples,42,trace)

    def test_direction_and_isolation(self):
        mask = self.model.reconstruction_mask(1,'cpu',0,torch.arange(4)[None])
        idx = mask.byte().argsort(dim=1,stable=True)[:,:16]
        def label(x):
            return ep.target(self.teacher,x,mask,idx)
        x = self.data[0]['video'][None]
        torch.testing.assert_close(label(x),-label(x.flip(1)),rtol=0,atol=0)
        self.assertTrue(label(x).norm()>0)
        self.assertEqual(float(label(x[:,:1].expand_as(x)).norm()),0)
        trace = []
        loss,p,y = self.run_ep(self.data,trace)
        torch.testing.assert_close(loss,active_clip_loss(self.model,self.data,42))
        self.assertEqual(len(y),6)
        self.assertFalse(y.requires_grad)
        self.assertEqual([a for _,a in trace],[[0,1,2,3],[1,2,3],[1,3],[1]])
        for i in (1,2,3):
            _,a,b = self.run_ep([self.data[i]])
            ids = {1:[0,3,5],2:[1],3:[2,4]}[i]
            torch.testing.assert_close(a,p[ids])
            torch.testing.assert_close(b,y[ids])
        later = copy.deepcopy(self.data)
        later[1]['video'][16:] = 0
        _,a,b = self.run_ep(later)
        torch.testing.assert_close(p[:3],a[:3])
        self.assertGreater(float((y[0]-b[0]).norm()),0)
        grad = torch.autograd.grad((p[-1]-y[-1]).square().mean(),trace[0][0])[0]
        self.assertGreater(float(grad[1].norm()),0)
        self.assertEqual(float(grad[[0,2,3]].norm()),0)
        _,a,b = self.run_ep(self.data[:1])
        self.assertEqual(len(a)+len(b),0)

    def test_pair_denominator_and_export(self):
        train = SimpleNamespace(dataset=SimpleNamespace(epoch=SimpleNamespace(value=0)))
        records = [dict(frames=len(s['video'])) for s in self.data]
        exp = ep.Predictive(self.model,train,None,'mae',{},True,False)
        exp.seed,exp.teacher = 42,self.teacher
        exp.calibration = dict(weight=.1,rms=.5)
        exp.pair_table = ep.pair_weights(records,4,42,0)
        full = exp.loss(self.data)
        split = sum(exp.loss([s])/4 for s in self.data)
        torch.testing.assert_close(full,split)
        w = self.model.ep_head.weight
        a,b = [torch.autograd.grad(v,w)[0] for v in (full,split)]
        torch.testing.assert_close(a,b)
        self.assertGreater(float(a.norm()),0)
        opt = torch.optim.AdamW(self.model.parameters(),lr=1e-4)
        exp.loss(self.data).backward()
        opt.step()
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        student = copy.deepcopy(self.model)
        student.load_state_dict(self.model.state_dict(),strict=True)
        other = torch.optim.AdamW(student.parameters(),lr=1e-4)
        other.load_state_dict(opt.state_dict())
        torch.testing.assert_close(other.state[student.ep_head.weight]['exp_avg'],opt.state[w]['exp_avg'])
        self.teacher.load_state_dict(ep.clean(student),strict=True)
        torch.testing.assert_close(self.teacher.forward_features(self.data[1]['video'][None]),
                                   student.eval().forward_features(self.data[1]['video'][None]))
