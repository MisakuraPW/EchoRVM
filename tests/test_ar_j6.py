import unittest

import torch
from torch import nn
from torch.nn import functional as F
from research_pipeline.ar_j6 import Tap, Reader, Exit, eligible, optimizer


class Backbone(nn.Module):
    forward_variant = 'mid_read'
    read_after_block = 6

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(7)])
        self.scale = nn.Parameter(torch.ones(()))
        self.calls = 0

    def stream_clip(self, x, state):
        self.calls += 1
        frames = x[:, ::2, None, None].expand(-1,-1,196,384).clone()
        frames[...,0] += 1
        if state is not None:
            frames[...,1] += state[:,None,None]
        tokens = self.blocks[6](frames.flatten(1,2))
        final = tokens.reshape_as(frames)*2
        return dict(features=final,final_state=x[:,0]+1)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(384))

    def forward(self, x, grid):
        return (x+self.pos_embed)[...,0]


class J6Tests(unittest.TestCase):
    def test_tap(self):
        net = Backbone()
        reader = Reader(Tap(net))
        rows = [dict(video=torch.arange(16.), targets=(2,3)),
                dict(video=torch.arange(32.)+2, targets=(1,31))]
        z = reader(rows)
        self.assertEqual(net.calls,2)
        self.assertFalse(net.blocks[6]._forward_pre_hooks)
        final,mid = z.chunk(2,-1)
        self.assertEqual(final[:,:,0,0].tolist(),[[6.,6.],[6.,66.]])
        self.assertEqual(final[:,:,0,1].tolist(),[[4.,4.],[4.,70.]])
        torch.testing.assert_close(mid,F.layer_norm(final/2,(384,)))
        for i,row in enumerate(rows):
            torch.testing.assert_close(reader([row])[0],z[i])

    def test_exit(self):
        head = Exit(Decoder())
        z = torch.randn(2,196,768)
        torch.testing.assert_close(head(z,14),head.decoder(z[:,:,:384],14),rtol=0,atol=0)
        opt = optimizer(head)
        head(z,14).sum().backward()
        opt.step()
        self.assertGreater(abs(head.alpha.item()),0)
        self.assertEqual(opt.param_groups[1]['weight_decay'],0)
        self.assertEqual(opt.param_groups[1]['lr'],.001)

    def test_gate(self):
        anchor = dict(instant=3.77,dice=.9262)
        timing = dict(shared=dict(all_ms=[77]),two=dict(all_ms=[132]))
        decision = dict(faster=True,identical_ef=True,candidate=False)
        m = dict(instant=3.76,dice_mean=.9251)
        self.assertTrue(eligible(m,anchor,decision,timing))
        self.assertFalse(eligible(dict(m,dice_mean=.9253),anchor,decision,timing))
        self.assertFalse(eligible(m,anchor,dict(decision,identical_ef=False),timing))
        self.assertFalse(eligible(dict(m,instant=3.83),anchor,decision,timing))
