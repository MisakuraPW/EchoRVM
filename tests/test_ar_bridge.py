from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from models.forward_temporal_mae import ForwardTemporalMAE
from research_pipeline.ar_bridge import Bridge, Trajectory, discrepancy, nested_view
from research_pipeline.mae_execution import active_clip_loss


class TestBridge(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)
        torch.set_num_threads(1)
        self.model = ForwardTemporalMAE(
            img_size=56, patch_size=8, local_frames=16, clip_count=4, embed_dim=24, depth=2,
            num_heads=4, decoder_embed_dim=24, decoder_depth=1, decoder_num_heads=4, in_chans=3,
            tubelet_size=2, mask_ratio=.6, core_depth=1, memory_mode='global', frame_readout='repeat',
            reconstruction_recent_frames=64, norm_pix_loss=True, research_mask='tube',
            forward_variant='mid_read', read_after_block=1)
        train = SimpleNamespace(dataset=SimpleNamespace(epoch=SimpleNamespace(value=0)))
        self.exp = Bridge(self.model, train, None, 'mae', {}, True, False)
        self.exp.teacher = deepcopy(self.model).eval().requires_grad_(False)
        self.exp.seed = 42
        self.exp.calibration = dict(weight=.1)
        self.data = [dict(video=torch.rand(n, 1, 56, 56), record_index=i)
                     for i, n in enumerate((16, 64, 32, 48))]

    def test_nested_coordinates(self):
        order = torch.rand(4, 196).argsort(1)
        indices = (order[:, :19].sort(1).values[:, None, :] + torch.arange(8)[None, :, None] * 196).flatten(1)
        mask, wide, pos = nested_view(order, indices, 8, 38)
        self.assertTrue((~mask).sum(1).eq(304).all())
        self.assertFalse(mask.gather(1, indices).any())
        torch.testing.assert_close(wide.gather(1, pos), indices)

    def test_seam(self):
        from research_pipeline.ar_rellag import attach,local_view
        from research_pipeline.ar_seam import Seam,seam_target
        exp = Seam(self.model,self.exp.train,None,'mae',{},True,False)
        exp.teacher,exp.seed = self.exp.teacher,42
        attach(self.model,seam=True)
        exp.calibration = dict(rms=.3,weight=.1)
        u,v = self.data[0]['video'][None].expand(-1,-1,3,-1,-1).split(8,1)
        order = torch.rand(1,49).argsort(1)
        idx = (order[:,:19].sort(1).values[:,None,:]+torch.arange(8)[None,:,None]*49).flatten(1)
        _,wide,pos = nested_view(order,idx,8,38)
        def change(a,b):
            z = local_view(exp.teacher,torch.cat((a,b),1),wide,unit=False)
            return z[:,4:]-z[:,:4]
        target = seam_target(exp.teacher,u,v,wide,pos)
        self.assertTrue(target.norm()>0)
        self.assertFalse(seam_target(exp.teacher,u,u,wide,pos).any())
        torch.testing.assert_close(target,-seam_target(exp.teacher,v,u,wide,pos))
        torch.testing.assert_close(target,((change(u,v)-change(v,u))*.5)[:,:,pos[0,:19]])
        pixel,obs = exp.observe(self.data)
        self.assertEqual(sum(len(ids) for ids,_,_ in obs.rows),6)
        torch.testing.assert_close(pixel,active_clip_loss(self.model,self.data,42))
        torch.testing.assert_close(exp.loss(self.data),torch.stack([exp.loss([s]) for s in self.data]).mean())
        changed = deepcopy(self.data)
        changed[1]['video'][32:] = 0
        torch.testing.assert_close(obs.rows[0],exp.observe(changed)[1].rows[0])
        obs.loss(.3).backward()
        for m in (self.model.memory,self.model.feature_fusion,self.model.lag_predictor):
            self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in m.parameters()))
        self.assertFalse(any(p.grad is not None for p in exp.teacher.parameters()))

    def test_relative_lags(self):
        from research_pipeline.ar_rellag import attach, RelLag
        exp = RelLag(self.model,self.exp.train,None,'mae',{},True,False)
        exp.teacher,exp.seed = self.exp.teacher,42
        attach(self.model)
        exp.calibration = dict(center=[0.,0.],scale=[1.,1.],weight=.1)
        pixel,trace = exp.observe(self.data)
        torch.testing.assert_close(pixel, active_clip_loss(self.model,self.data,42),rtol=0,atol=0)
        self.assertEqual([sum(len(ids) for ids,k,_,_ in trace.rows if k==lag) for lag in (0,1)],[6,3])
        solo = torch.stack([exp.loss([s]) for s in self.data]).mean()
        torch.testing.assert_close(exp.loss(self.data),solo)
        changed = deepcopy(self.data)
        changed[1]['video'][32:] = 0
        _,other = exp.observe(changed)
        torch.testing.assert_close(trace.rows[0],other.rows[0])
        _,static = exp.observe([dict(video=self.data[0]['video'].repeat(4,1,1,1),record_index=0)])
        self.assertTrue(all(y.abs().max()<1e-5 for _,_,_,y in static.rows))
        sum(trace.losses([0,0],[1,1])).backward()
        for m in (self.model.memory,self.model.feature_fusion,self.model.lag_predictor):
            self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in m.parameters()))
        self.assertFalse(any(p.grad is not None for p in exp.teacher.parameters()))
        exp.native_config,exp.pretraining_protocol = {},{}
        self.assertEqual(exp.model_export()['model_state_dict'].keys(),exp.teacher.state_dict().keys())

    def test_mixed_lengths_pixel_and_grad(self):
        pixel, spatial, motion = self.exp.components(self.data)
        torch.testing.assert_close(pixel, active_clip_loss(self.model, self.data, 42), atol=0, rtol=0)
        pooled = torch.stack([pixel, spatial, motion])
        separate = torch.stack([torch.stack(self.exp.components([s])) for s in self.data]).mean(0)
        torch.testing.assert_close(pooled, separate)
        (spatial + motion).backward()
        for layer in [self.model.memory, self.model.feature_fusion]:
            self.assertGreater(sum(float(p.grad.norm()) for p in layer.parameters() if p.grad is not None), 0)
        self.assertTrue(all(p.grad is None for p in self.exp.teacher.parameters()))
        self.assertEqual(self.model.state_dict().keys(), self.exp.teacher.state_dict().keys())

    def test_causal_and_independent(self):
        def trace(records):
            observer = Trajectory(self.exp.teacher, len(records))
            steps = []
            def collect(*args):
                observer(*args)
                steps.append((observer.state, observer.totals))
            active_clip_loss(self.model, records, 42, observer=collect)
            return steps
        original = trace(self.data)
        changed = deepcopy(self.data)
        changed[1]['video'][16:] = 0
        new = trace(changed)
        torch.testing.assert_close(original[0], new[0])
        torch.testing.assert_close(original[-1][1][[0, 2, 3]], new[-1][1][[0, 2, 3]])
        self.assertGreater((original[-1][1][1] - new[-1][1][1]).norm().item(), 0)

    def test_split_depth_respects_the_two_paths(self):
        pixel, spatial, temporal = self.exp.components(self.data)
        self.exp.calibration['spatial_block'] = 1
        x, shape, motion = self.exp.components(self.data)
        torch.testing.assert_close(x, pixel, rtol=0, atol=0)
        torch.testing.assert_close(motion, temporal, rtol=0, atol=0)
        self.assertNotEqual(float(spatial.detach()), float(shape.detach()))
        shape.backward(retain_graph=True)
        self.assertGreater(float(self.model.blocks[0].mlp.fc1.weight.grad.norm()), 0)
        for mod in [self.model.blocks[1], self.model.memory, self.model.feature_fusion]:
            for p in mod.parameters():
                if p.grad is not None:  # Joint statistics may materialize zero gradients.
                    self.assertEqual(int(p.grad.count_nonzero()), 0)
        motion.backward()
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in self.model.memory.parameters()))
        self.assertEqual(len(self.model.blocks[0]._forward_hooks), 0)
        self.assertEqual(len(self.exp.teacher.blocks[0]._forward_hooks), 0)

    def test_no_pixel_training_in_latent_branch(self):
        self.exp.calibration['latent_only'] = True
        objective = self.exp.loss(self.data)
        self.assertGreater(float(self.exp.last_metrics['pixel']), 0)
        objective.backward()
        self.assertTrue(all(p.grad is None for p in self.model.decoder_pred.parameters()))
        self.assertTrue(all(p.grad is None for p in self.exp.teacher.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in self.model.feature_fusion.parameters()))

    def test_taps_cleanup_on_failure(self):
        self.exp.calibration['spatial_block'] = 1
        with self.assertRaises(ValueError):
            self.exp.components([])
        self.assertEqual(len(self.model.blocks[0]._forward_hooks), 0)
        self.assertEqual(len(self.exp.teacher.blocks[0]._forward_hooks), 0)
        self.exp.calibration['spatial_block'] = 2
        with self.assertRaises(ValueError):
            self.exp.components(self.data)

    def test_previous_clip_receives_temporal_gradient(self):
        x = torch.randn(2, 8 * 19, 24, requires_grad=True)
        y = torch.randn(2, 8 * 38, 24)
        pos = torch.arange(8 * 19)[None, :].expand(2, -1)
        _, _, means = discrepancy(x, y, pos, 8)
        _, temporal, _ = discrepancy(torch.randn_like(x), torch.randn_like(y), pos, 8, means)
        grad = torch.autograd.grad(temporal[0], x)[0]
        self.assertGreater(float(grad[0].norm()), 0)
        self.assertEqual(float(grad[1].norm()), 0)
