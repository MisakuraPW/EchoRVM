import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from research_pipeline import camus_biplane as bp
from research_pipeline import camus_augment as aug
from research_pipeline import camus_single as single
from research_pipeline import camus_transfer as cr
from research_pipeline import camus_transfer_data as data
from research_pipeline import camus_transfer_metrics as metrics
from research_pipeline.ar_jf import Refiner
from tests.test_ar_jm import Backbone
from tools import compare_camus_val as compare
from tools import confirm_camus_transfer as confirm
from tools import eval_camus_quality as quality
from tools import report_camus_transfer as summary
from tools import run_camus_transfer as runner


class FourClasses(nn.Module):
    def forward(self, z, grid):
        margin = z[:, 0, :4].view(-1, 4, 1, 1)
        return margin.expand(-1, -1, 112, 112)


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def test_official_split_duplicates(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)/'database_split'
            folder.mkdir()
            for name, lo, hi in [('training', 0, 400), ('validation', 400, 450), ('testing', 450, 500)]:
                (folder/f'subgroup_{name}.txt').write_text(
                    '\n'.join(f'patient{i:04d}' for i in range(lo,hi)), encoding='utf-8')
            self.assertEqual(len(data.patients(Path(root))['training']), 400)
            src = folder/'subgroup_validation.txt'
            (folder/'subgroup_testing.txt').write_bytes(src.read_bytes())
            with self.assertRaisesRegex(ValueError, 'overlapping'):
                data.patients(Path(root))

    def test_reverse_endpoint_only_changes_labels(self):
        x = np.arange(5*3*2).reshape(5,3,2)
        np.testing.assert_equal(data.endpoint_order(x, x[[4,0]], [4,0]), [4,0])
        np.testing.assert_equal(data.endpoint_order(x, x[[4,0]], [0,4]), [4,0])
        with self.assertRaises(ValueError):
            data.endpoint_order(x, x[[3,0]], [4,0])
        with self.assertRaises(ValueError):
            data.endpoint_order(x, x[[4,0]], [4,1])

    def test_lv_mass(self):
        decoder = nn.Module()
        decoder.patch_size = 8
        decoder.head = nn.Linear(7, 128)
        v = torch.randn(12, 7)
        before = decoder.head(v).view(12, 64, 2).softmax(-1)
        cr.expand_seg(decoder)
        after = decoder.head(v).view(12, 64, 4).softmax(-1)
        torch.testing.assert_close(before[:, :, 1], after[:, :, 1])
        torch.testing.assert_close(before[:, :, 0], after[:, :, [0,2,3]].sum(-1))

    def test_variable_ef_ignores_descriptor_pad(self):
        head = TemporalEFReadout(12)
        x = torch.randn(3, 48, 12, requires_grad=True)
        lengths = torch.tensor([9,16,39])
        y = cr.read_ef(head, x, lengths)
        expected = torch.cat([head(x[i:i+1,:n]) for i,n in enumerate(lengths)])*100
        torch.testing.assert_close(y, expected, atol=1.e-5, rtol=1.e-5)
        y.sum().backward()
        for i,n in enumerate(lengths):
            self.assertFalse(x.grad[i,n:].any())
            self.assertTrue(x.grad[i,:n].any())

    def test_resampling_uses_only_true_frames(self):
        x = torch.arange(48).float().view(1, 48, 1, 1).repeat(4, 1, 1, 1)
        lengths = [42, 32, 17, 10]
        for i,t in enumerate(lengths):
            x[i, t:] = 1.e6
        y = cr.phase_resample(x, lengths)
        for i,t in enumerate(lengths):
            torch.testing.assert_close(y[i,:,0,0], torch.linspace(0, t-1, 32))
            self.assertEqual(y[i,0,0,0], x[i,0,0,0])
            self.assertEqual(y[i,-1,0,0], x[i,t-1,0,0])
        with self.assertRaises(ValueError):
            cr.phase_resample(x, [49, 32, 17, 10])

    def test_pace_preserves_each_real_endpoint_and_excludes_padding(self):
        lengths = [42, 32, 17, 10, 2]
        x = torch.arange(48).view(1,48,1,1).repeat(len(lengths),1,1,1)
        for i,n in enumerate(lengths):
            x[i,n:] = -100
        rng = torch.Generator().manual_seed(42)
        state = torch.get_rng_state()
        out = cr.vary_pace(x, lengths, rng)
        torch.testing.assert_close(torch.get_rng_state(),state)
        torch.testing.assert_close(out,cr.vary_pace(x,lengths,rng.manual_seed(42)))
        self.assertFalse(torch.equal(out[0,:42],x[0,:42]))
        for i,n in enumerate(lengths):
            times = out[i,:,0,0]
            self.assertEqual(times[0], 0)
            self.assertTrue((times[n-1:] == n-1).all())
            self.assertTrue(((times.diff() >= 0) & (times.diff() <= 2)).all())
        with self.assertRaisesRegex(ValueError,'only available for training'):
            cr.Cines([Path('validation/invalid')], 'cpu', pace=True)
        with self.assertRaisesRegex(ValueError,'native'):
            cr.Cines([Path('training/invalid')], 'cpu', 'phase32', pace=True)
        with self.assertRaisesRegex(ValueError,'lengths'):
            cr.vary_pace(x, [49,32,17,10,2], rng)

    def test_duration_respects_padding_and_can_cross_clip_boundaries(self):
        lengths = [42,17,16,2]
        video = torch.arange(48).view(1,48,1,1).repeat(4,1,1,1)
        for i,n in enumerate(lengths):
            video[i,n:] = -100
        stretch = cr.varied_lengths(lengths)
        self.assertEqual(stretch, [50,20,19,2])
        self.assertEqual(cr.varied_lengths(lengths,42), cr.varied_lengths(lengths,42))
        actual = [50,14,19,2]
        out = cr.vary_pace(video,lengths,torch.Generator().manual_seed(5),actual)
        self.assertEqual(out.shape,(4,64,1,1))
        for i,n in enumerate(actual):
            self.assertEqual(out[i,0].item(),0)
            self.assertTrue((out[i,n-1:] == lengths[i]-1).all())
            self.assertTrue((out[i,:,0,0].diff() >= 0).all())
        with self.assertRaises(ValueError):
            cr.Cines([Path('training/bad')],'cpu',duration=True)
        with self.assertRaises(ValueError):
            cr.Cines([Path('validation/bad')],'cpu',pace=True,duration=True)

    def test_duration_packing_keeps_mask_ef_view_and_original_lengths(self):
        d = cr.Cines.__new__(cr.Cines)
        d.lengths, d.durations = [17,16], [14,19]
        d.labels = torch.tensor([44.,44.])
        d.pace_rng = torch.Generator().manual_seed(13)
        d.video = torch.stack([torch.arange(32),100+torch.arange(32)])[:,:,None,None]
        d.sampling, d.detail, d.regularize, d.fractions = 'native',False,False,None
        d.masks = torch.tensor([[1,2],[3,4]])[:,:,None,None]
        with patch.object(cr,'translate',side_effect=lambda *x:x):
            ids,x,n,_,m = d.batch([0,1],True)
        self.assertEqual((ids,n),([1,0],[19,14]))
        self.assertEqual(m.flatten().tolist(),[3,4,1,2])
        self.assertEqual([x[0,18].item(),x[1,13].item()],[115.,16.])
        ids,x,n,_,m = d.batch([0,1])
        self.assertEqual((ids,n),([0,1],[17,16]))
        torch.testing.assert_close(x,d.video.float())

    def test_spatial_transfer_does_not_mix_times(self):
        x = torch.arange(8).float()[:,None,None].expand(8, 196, 4).reshape(1,-1,4)
        positions = cr.spatial_positions(x, 8, 14, 20)
        torch.testing.assert_close(positions.reshape(8,400,4), torch.arange(8).float()[:,None,None].expand(8,400,4))
        p = cr.spatial_positions(nn.Parameter(x[:, :196]), 1, 14, 20)
        self.assertTrue(isinstance(p, nn.Parameter) and p.requires_grad)
        with self.assertRaises(ValueError):
            cr.spatial_positions(x, 8, 16, 20)

    def test_resolution_preserves_original_coordinates(self):
        masks = np.zeros((2, 320, 160), np.uint8)
        masks[:, 16:280, 40:122] = 2
        small = data.resize(masks, mask=True, side=160)
        logits = torch.nn.functional.one_hot(torch.from_numpy(small).long(), 4).movedim(-1, 1).float()
        np.testing.assert_array_equal(metrics.native_masks(logits, (320,160)), masks)

    def test_detail_alignment_zero_residual_and_gradients(self):
        detail = cr.ContourDetail()
        low = torch.randn(4, 4, 16, 16, requires_grad=True)
        frame = torch.rand(4, 32, 32)
        out = detail(frame, low)
        expected = torch.nn.functional.interpolate(low, scale_factor=2, mode='bilinear', align_corners=False)
        torch.testing.assert_close(out, expected)
        out.square().mean().backward()
        self.assertGreater(float(detail.exit[-1].weight.grad.norm()), 0)
        self.assertGreater(float(low.grad.norm()), 0)
        with self.assertRaises(ValueError):
            detail(frame[:2], low)
        y = torch.zeros(2, 2, 16, 16, dtype=torch.uint8)
        y[:, 0, 7, 5] = 1
        y[:, 1, 8, 6] = 3
        high = y.repeat_interleave(2, 2).repeat_interleave(2, 3)
        high[1,1,31,31] = 2
        with patch.object(torch, 'randint', return_value=torch.tensor([[-2,1],[2,-1]])):
            _, gt, im2, gt2 = cr.translate(y.float(),y,high.float(),high)
        torch.testing.assert_close(gt2.float(), im2)
        torch.testing.assert_close(gt[0], gt2[0,:,::2,::2])
        torch.testing.assert_close(gt[1], y[1])
        torch.testing.assert_close(gt2[1], high[1])

    def test_view_detail_uses_original_cine_ids_for_both_endpoints(self):
        net = nn.Module()
        net.detail = cr.ContourDetail(view_detail=True)
        fine = torch.rand(8, 32, 32)
        low = torch.randn(8, 4, 16, 16, requires_grad=True)
        base = torch.nn.functional.interpolate(low, scale_factor=2, mode='bilinear', align_corners=False)
        ids = [7, 0, 4, 1]
        torch.testing.assert_close(cr.refine(net, fine, low, ids), base)
        with self.assertRaisesRegex(ValueError, 'index'):
            net.detail(fine, low)
        with torch.no_grad():
            net.detail.exit[-1].bias.copy_(torch.arange(8))
        out = cr.refine(net, fine, low, ids)
        expected = torch.arange(8).view(2,4)[[1,1,0,0,0,0,1,1]]
        torch.testing.assert_close(out, base + expected[:,:,None,None])
        out[:2].mean().backward()
        grad = net.detail.exit[-1].weight.grad
        self.assertFalse(grad[:4].any())
        self.assertGreater(float(grad[4:].norm()), 0)
        torch.testing.assert_close(cr.refine(net, fine[:2], low[:2], [7]), out[:2])
        with patch.object(cr, 'model') as build:
            cr.from_protocol('t6', 'cpu', {'detail': True, 'view_detail': True})
            self.assertTrue(build.call_args.kwargs['view_detail'])
            cr.from_protocol('t6', 'cpu', {})
            self.assertFalse(build.call_args.kwargs['view_detail'])

    def test_wide_context_keeps_initial_output_and_receives_mask_gradients(self):
        low = torch.randn(4, 4, 16, 16, requires_grad=True)
        img = torch.rand(4, 32, 32)
        detail = cr.ContourDetail(deep=True)
        torch.testing.assert_close(detail(img,low), cr.ContourDetail()(img,low))
        with torch.no_grad():
            detail.exit[-1].weight.normal_()
        z = detail(img,low)
        cr.seg_loss(z,torch.randint(4,(4,32,32))).backward()
        for layer in (detail.whole, detail.restore_context):
            self.assertGreater(float(layer[0].weight.grad.norm()), 0.)
        self.assertGreater(float(low.grad.norm()),0.)
        with patch.object(cr, 'model') as build:
            cr.from_protocol('t6','cpu',dict(detail=True,deep_detail=True))
            self.assertTrue(build.call_args.kwargs['deep_detail'])

    def test_plane_conditioning_is_signed_trainable_and_replayed(self):
        with self.assertRaises(ValueError):
            cr.ContourDetail(deep=True,plane_context=True)
        base = cr.ContourDetail(deep=True,view_detail=True)
        with torch.no_grad():
            base.exit[-1].weight.normal_()
        head = cr.ContourDetail(deep=True,view_detail=True,plane_context=True)
        self.assertEqual(head.load_state_dict(base.state_dict(),strict=False).missing_keys, ['plane_affine'])
        x,coarse = torch.rand(2,32,32),torch.randn(2,4,16,16)
        views = torch.tensor([0,1])
        expected = base(x,coarse,views)
        first = head(x,coarse,views)
        torch.testing.assert_close(first,expected)
        first.square().mean().backward()
        self.assertGreater(float(head.plane_affine.grad.norm()),0.)
        with torch.no_grad():
            head.plane_affine.normal_()
        self.assertFalse(torch.allclose(expected,head(x,coarse,views)))
        with patch.object(cr,'model') as build:
            cr.from_protocol('t6','cpu',dict(detail=True,view_detail=True,deep_detail=True,plane_context=True))
            self.assertTrue(build.call_args.kwargs['plane_context'])

    def test_endpoint_motion_keeps_actual_local_frames_only(self):
        x = torch.rand(4,48,12,12)
        lengths = [35,17,16,7]
        expected = []
        for record, length in zip(x, lengths):
            for block, pos in [(record[:min(length,16)],0), (record[max(0,length-16):length],-1)]:
                expected.append(torch.stack([block[pos]-block.mean(0), block.std(0,unbiased=False)]))
            record[length:] = float('nan')
        out = cr.local_motion(x,lengths)
        torch.testing.assert_close(out,torch.stack(expected))
        x[0,16:19] = 200
        torch.testing.assert_close(out,cr.local_motion(x,lengths))
        torch.testing.assert_close(out[-2:],cr.local_motion(x[-1:,:7],[7]))
        torch.testing.assert_close(out[[1,0]],cr.local_motion(x[:1,:35].flip(1),[35]))
        with self.assertRaises(ValueError):
            cr.local_motion(x[:1], [50])

    def test_motion_residual_is_identity_at_init_and_trainable_per_cine(self):
        net = nn.Module()
        net.detail = cr.ContourDetail(deep=True,view_detail=True,motion=True)
        low = torch.randn(4,4,16,16)
        img = torch.rand(4,32,32)
        x = torch.rand(2,32,16,16,requires_grad=True)
        with torch.no_grad():
            net.detail.exit[-1].weight.normal_()
        z = cr.refine(net,img,low,[3,0],x,[25,11])
        torch.testing.assert_close(z,cr.refine(net,img,low,[3,0],x.detach().flip(1),[25,11]))
        z.mean().backward()
        self.assertGreater(float(net.detail.motion[-1].weight.grad.norm()),0.)
        with torch.no_grad():
            net.detail.motion[-1].weight.normal_()
        x.grad = None
        z = cr.refine(net,img,low,[3,0],x,[25,11])
        z[0].square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad[0,:16].norm()),0.)
        self.assertFalse(x.grad[0,16:].any() or x.grad[1].any())
        torch.testing.assert_close(z[:2],cr.refine(net,img[:2],low[:2],[3],x[:1],[25]),
                                   rtol=1e-4,atol=2e-5)
        with self.assertRaises(ValueError):
            cr.refine(net,img,low,[3,0])
        with patch.object(cr, 'model') as build:
            cr.from_protocol('t6','cpu',dict(detail=True,align_tail=True,motion_detail=True))
            self.assertTrue(build.call_args.kwargs['motion_detail'])

    def test_detail_uses_endpoint_tokens_once_and_routes_gradients_per_plane(self):
        net = nn.Module()
        net.detail = cr.ContourDetail(deep=True,view_detail=True,token_dim=8)
        x = torch.rand(2,16,16,16)
        frames = torch.rand(4,32,32)
        low = torch.randn(4,4,16,16)
        tokens = torch.randn(4,4,8,requires_grad=True)
        with torch.no_grad():
            net.detail.exit[-1].weight.normal_()
        with patch.object(cr,'forward',return_value=(torch.ones(2),low,tokens)) as encode:
            pred, coarse, first = cr.predict(net,x,[16,12],[1,0],frames)
        encode.assert_called_once()
        self.assertTrue(encode.call_args.kwargs['return_planes'])
        torch.testing.assert_close(coarse,low)
        torch.testing.assert_close(first,cr.refine(net,frames,low,[1,0],tokens=-tokens))
        first.mean().backward()
        self.assertGreater(float(net.detail.lateral[-1].weight.grad.norm()),0.)
        tokens.grad = None
        with torch.no_grad():
            net.detail.lateral[-1].weight.normal_()
        now = cr.refine(net,frames,low,[1,0],tokens=tokens)
        now[1].square().mean().backward()
        self.assertGreater(float(tokens.grad[1].norm()),0.)
        self.assertFalse(tokens.grad[[0,2,3]].any())
        with self.assertRaises(ValueError):
            cr.refine(net,frames,low,[1,0],tokens=tokens[:,:3])
        with self.assertRaises(ValueError):
            cr.ContourDetail(token_dim=8)
        with patch.object(cr,'model') as build:
            cr.from_protocol('t6','cpu',dict(detail=True,deep_detail=True,token_detail=True))
            self.assertTrue(build.call_args.kwargs['token_detail'])

    def test_area_targets_match_native_occupancy_and_stay_train_only(self):
        mask = np.zeros((2,448,448), np.uint8)
        mask[0,0,0] = 1
        mask[0,1,0:2] = 2
        mask[1,:,::2] = 3
        fractions = cr.fractional_targets(mask)
        self.assertEqual(fractions.shape,(2,3,224,224))
        np.testing.assert_allclose(fractions[0,:,0,0], [.25,.50,0.])
        np.testing.assert_allclose(fractions[1,2], .50)
        with self.assertRaises(ValueError):
            cr.Cines([Path('validation/bad')],'cpu',area_targets=True)
        with self.assertRaises(ValueError):
            cr.Cines([Path('training/bad')],'cpu',area_targets=True,regularize=True)

    def test_area_translation_and_detail_loss(self):
        low = torch.zeros(2,2,8,8,dtype=torch.uint8)
        low[0,:,2:5,2:5] = 2
        low[1,:,7,:] = 1
        high = low.repeat_interleave(2,2).repeat_interleave(2,3)
        fg = (high[:,:,None] == torch.arange(1,4)[None,None,:,None,None]).half()
        with patch.object(torch, 'randint', return_value=torch.ones(2,2,dtype=torch.long)):
            _, _, _, labels, targets = cr.translate(low.float(),low,high.float(),high,fg)
        torch.testing.assert_close(targets[0],fg[0].roll((2,2),(-2,-1)))
        torch.testing.assert_close(targets[1],fg[1])
        z = torch.randn(4,4,16,16,requires_grad=True)
        hard = cr.seg_loss(z,labels.flatten(0,1))
        target = targets.flatten(0,1)
        torch.testing.assert_close(cr.seg_loss(z,target),hard)
        cr.seg_loss(z,target*.5).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.norm()),0.)
        with self.assertRaises(ValueError):
            cr.seg_loss(z,target,wall=True)

    def test_detail_original_grid_letterbox(self):
        # Odd letterbox width must be scaled, not recomputed and rounded a second time.
        src = np.zeros((2,173,237), np.uint8)
        src[:, :, :] = 3
        gt = data.resize(src, mask=True, side=112, scale=2)
        logits = torch.nn.functional.one_hot(torch.as_tensor(gt).long(),4).movedim(-1,1).float()
        np.testing.assert_array_equal(metrics.native_masks(logits, (173,237), 2), src)

    def test_myocardial_boundary_loss_is_local_and_finite(self):
        gt = torch.zeros(2,32,32,dtype=torch.long)
        gt[0,5:27,5:27] = 2
        gt[0,10:22,10:22] = 1
        gt[0,28:31,:3] = 3
        z = torch.zeros(2,4,32,32,requires_grad=True)
        loss = cr.wall_boundaries(z,gt)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad[0,:,4:6,16].abs().sum()),0.)
        self.assertGreater(float(z.grad[0,:,9:11,16].abs().sum()),0.)
        self.assertFalse(z.grad[1].any() or z.grad[0,:,16,16].any() or z.grad[0,:,29,1].any())
        good = torch.nn.functional.one_hot(gt,4).movedim(-1,1).float()*10
        self.assertLess(cr.wall_boundaries(good,gt).item(), .001)
        self.assertGreater(cr.wall_boundaries(good[:,[0,2,1,3]],gt).item(),loss.item())
        self.assertEqual(cr.wall_boundaries(z,gt*0).item(),0.)
        torch.testing.assert_close(cr.seg_loss(good,gt,False),cr.seg_loss(good,gt))

    def test_regularization_cine_consistency_and_crop_guard(self):
        y = torch.zeros(3, 2, 32, 32, dtype=torch.uint8)
        y[:, :, 8:20, 10:22] = 1
        y[0, :, 0, 0] = 3
        x = y[:, :1].float().clamp(0,1).expand(-1, 16, -1, -1)
        im, gt = x[:, :2], y
        values = torch.full((7,3), .5)
        values[1] = 1
        values[3] = 1
        with patch.object(torch,'rand',return_value=values):
            xx, yy, hi, targets = aug.augment(x, y, im, gt)
        torch.testing.assert_close(xx[0], x[0])
        torch.testing.assert_close(yy[0], y[0])
        torch.testing.assert_close(xx[:,:2],hi)
        torch.testing.assert_close(yy,targets)
        self.assertGreater(yy[1].sum(),y[1].sum())
        perturbed, masks = aug.augment(x,y)
        torch.testing.assert_close(perturbed[:,0],perturbed[:,-1])
        torch.testing.assert_close(masks[:,0],masks[:,1])
        with self.assertRaisesRegex(ValueError,'only available for training'):
            cr.Cines([Path('validation/invalid')], 'cpu', regularize=True)

    def test_recurrent_packing_is_case_independent(self):
        net = nn.Module()
        net.backbone = Backbone()
        net.seg = FourClasses()
        net.refiner = Refiner()
        net.ef = TemporalEFReadout(384)
        n = [42,33,32,25,17,16,10]
        x = torch.rand(len(n), 48, 112, 112)
        for i,t in enumerate(n):
            x[i,t:] = x[i,t-1:t]
        with torch.no_grad():
            batch_y, batch_seg = cr.forward(net, x, n)
            for i,t in enumerate(n):
                y, seg = cr.forward(net, x[i:i+1, :((t+15)//16)*16], [t])
                torch.testing.assert_close(batch_y[i:i+1], y, atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(batch_seg[2*i:2*i+2], seg)
        with self.assertRaises(ValueError):
            cr.forward(net, x, n[::-1])

    def test_balance_only_scales_direct_ef_feedback_to_backbone(self):
        net = nn.Module()
        net.backbone, net.seg = Backbone(), FourClasses()
        net.refiner, net.ef = Refiner(), TemporalEFReadout(384)
        net.ef.eval()
        net.align_tail = True
        x = torch.rand(2,32,112,112,requires_grad=True)

        def measure():
            pred, masks = cr.forward(net,x,[25,13])
            direct, head = torch.autograd.grad(pred.sum(), (x,net.ef.norm.weight), retain_graph=True)
            mask_grad, = torch.autograd.grad(masks[:,1].mean(),x)
            return pred.detach(), masks.detach(), head, mask_grad, direct

        original = measure()
        net.balance_backbone = True
        limited = measure()
        self.assertGreater(float(original[-1].norm()), 0)
        for before, after in zip(original[:-1],limited[:-1]):
            torch.testing.assert_close(before, after, atol=0, rtol=0)
        torch.testing.assert_close(limited[-1]*6,original[-1])
        net.eval()
        torch.testing.assert_close(measure()[-1], original[-1])

    def test_tail_context_does_not_add_ef_descriptors_or_recurrent_calls(self):
        calls = []
        class IdentityStream(nn.Module):
            def stream_clip(self, x, state):
                calls.append(x[:, :, 0, 0, 0].detach().clone())
                h = x[:, :, :1, 0, 0, None].expand(-1, -1, -1, 4)
                return dict(features=h[:,1::2], frame_outputs=h, final_state=h[:,-1])
        net = nn.Module()
        net.align_tail = True
        net.backbone, net.seg = IdentityStream(), FourClasses()
        net.refiner, net.ef = Refiner(), nn.Identity()
        lengths = [42,33,32,24,18,17,16,13]
        x = torch.arange(48.).expand(len(lengths), -1).clone()
        for i,n in enumerate(lengths):
            x[i,n:] = n-1 if n<=16 else -500
        x.requires_grad_(True)
        with patch.object(cr, 'read_ef', side_effect=lambda head,h,n:h[:,:,0]) as read, \
                patch.object(net.seg,'forward',wraps=net.seg.forward) as seg:
            y,_ = cr.forward(net, x[:,:,None,None].expand(-1,-1,112,112), lengths)
        self.assertEqual([len(v) for v in calls], [8,6,2])
        torch.testing.assert_close(calls[1][-1], torch.arange(1.,17.))
        torch.testing.assert_close(calls[2][-1], torch.arange(17.,33.))
        self.assertEqual(read.call_count, 1)
        ends = seg.call_args[0][0][1::2,0,0]
        torch.testing.assert_close(ends, torch.tensor(lengths).float()-1)
        for i,n in enumerate(lengths):
            torch.testing.assert_close(y[i,:n], torch.arange(float(n)))
        sum(y[i,:n].sum() for i,n in enumerate(lengths)).backward()
        expected = torch.arange(48)[None] < torch.tensor(lengths)[:,None]
        torch.testing.assert_close(x.grad, expected.float())

    def test_cine_translation_protects_both_ends(self):
        target = torch.zeros(2, 2, 15, 15, dtype=torch.uint8)
        target[0, 0, 0, 0] = 2
        target[:, 1, 6, 7] = 3
        video = target.float().repeat(1, 8, 1, 1)
        with patch.object(torch, 'randint', return_value=torch.tensor([[-3,1],[2,-1]])):
            shifted, labels = cr.translate(video, target)
        torch.testing.assert_close(shifted[0], video[0])
        torch.testing.assert_close(shifted, labels.float().repeat(1, 8, 1, 1))
        self.assertEqual(labels[1, 1, 8, 6], 3)

    def test_biplane_order_and_phase_invariance(self):
        self.assertEqual(bp.pair_order([5,0,4,1]), [1,3,2,0])
        for invalid in ([0,3], [2,1], [0], [0,1,0,1]):
            with self.assertRaises(ValueError):
                bp.pair_order(invalid)
        masks = torch.zeros(4,2,2,48,48)
        masks[:,:,0,6:42,8:40] = 1
        masks[:,0,1,14:34,12:36] = 1
        masks[:,1,1,11:37,14:34] = 1
        ref = bp.change(masks)
        self.assertTrue(((ref > 0) & (ref < 100)).all())
        torch.testing.assert_close(bp.change(masks.flip(1)), ref)
        reverse = masks.clone()
        reverse[:,1] = masks[:,1].flip(1)
        torch.testing.assert_close(bp.change(reverse), ref)
        torch.testing.assert_close(bp.change(masks[:,:,[0,0]]), torch.zeros(4))

    def test_validation_controls_can_share_a_combined_candidate(self):
        arms = ['a','b','both']
        combos = [['a','b','both'],['b','both']]
        self.assertEqual(compare.control_pairs(combos,arms),[('a','b'),('a','both'),('b','both')])
        self.assertEqual(compare.control_pairs([],arms),[])
        for invalid in [[['a']], [['a','a']], [['a','c']], combos + [['a','b']]]:
            with self.assertRaises(ValueError):
                compare.control_pairs(invalid,arms)

    def test_validation_comparison_conserves_patients(self):
        a = dict(length=np.array([[16,21],[17,18],[10,11],[19,25]]), poor=np.zeros((4,2),bool),
                 dice=np.full((4,2),90.), ef=np.array([50,45,40,61]), mae=np.arange(4.),
                 per_view=np.ones((4,2)), transfer_only=np.full(4,2.))
        b = dict(a, mae=a['mae']+3., dice=a['dice']-.5)
        report = compare.compare(a,b)
        self.assertEqual(report['any_at_most_16']['mae']['n'],2)
        self.assertEqual(report['all']['mae']['ci95'],[3.,3.])
        self.assertEqual(report['all']['dice_pct']['delta'],-.5)
        self.assertEqual(report['4CH']['at_most_16']['dice_pct']['n'],1)
        self.assertEqual(report['2CH']['poor']['single_view_mae']['n'],0)
        rows = list(summary.differences('new', report))
        self.assertEqual(len(rows), 39)
        self.assertEqual(report['any_tail_1_to_4']['mae']['n'], 2)
        self.assertEqual(report['4CH']['tail_1_to_4']['dice_pct']['n'], 1)
        self.assertEqual(rows[0]['candidate_minus_baseline'], 3.)
        self.assertEqual(rows[2]['metric'], 'same_formula_without_joint_training')
        empty = next(r for r in rows if r['view']=='2CH' and r['subset']=='poor')
        self.assertIsNone(empty['CI95_low'])
        with self.assertRaises(ValueError):
            compare.compare(a,dict(b, length=a['length'][::-1]))
        with self.assertRaises(ValueError):
            metrics.evaluate(nn.Module(), SimpleNamespace(paths=[Path('testing/fake')]), 1,
                             native=True, validation_rows={})

    def test_biplane_fit_train_only(self):
        gt = torch.zeros(8, 2, 40, 40)
        gt[:,0,2:38,5:35] = 1
        for i in range(4):
            gt[2*i:2*i+2,1,4+i:36-i,6+i:34-i] = 1
        labels = bp.change(gt.view(-1, 2, 2, 40, 40))*.8+3
        data = SimpleNamespace(masks=gt, labels=labels.repeat_interleave(2), side=40,
                               paths=[Path('training')/str(i) for i in range(len(gt))])
        np.testing.assert_allclose(bp.fit_train(data), [.8,3], atol=5e-5)
        for view in (0,1):
            np.testing.assert_allclose(bp.fit_train(data, view=view), [.8,3], atol=5e-5)
        target = bp.change(gt.view(-1, 2, 2, 40, 40), transverse=True)*.95+.5
        data.labels = target.repeat_interleave(2)
        np.testing.assert_allclose(bp.fit_train(data, transverse=True), [.95,.5], atol=5e-5)
        with self.assertRaisesRegex(ValueError,'only for a pair'):
            bp.fit_train(data, view=0, transverse=True)
        data.paths[1] = Path('validation/fake')
        with self.assertRaises(ValueError):
            bp.fit_train(data)
        with self.assertRaises(ValueError):
            bp.fit_train(data, view=1)

    def test_transverse_width_is_phase_invariant_and_suppresses_length_only_change(self):
        masks = torch.zeros(1,2,2,64,64)
        masks[:,:,0,4:60,20:44] = 1
        masks[:,:,1,12:52,20:44] = 1
        self.assertLess(bp.change(masks,transverse=True).item(), .1)
        self.assertGreater(bp.change(masks).item(), 20.)
        masks[:,:,1,:,20:32] = 0
        self.assertAlmostEqual(bp.change(masks,transverse=True).item(), 75., delta=.1)
        masks[:,0] = masks[:,0].flip(1)
        self.assertAlmostEqual(bp.change(masks,transverse=True).item(), 75., delta=.1)
        z = torch.randn(8,4,32,32,requires_grad=True)
        net = SimpleNamespace(geometry=torch.tensor([.95,.5]), transverse=True)
        width = cr.paired_shape(net,z)
        torch.testing.assert_close(width,bp.biplane(z,net.geometry,transverse=True))
        width.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all() and (z.grad.flatten(1).norm(dim=1)>0).all())
        with patch.object(cr, 'model') as build:
            cr.from_protocol('t6','cpu',dict(transverse=True))
            self.assertTrue(build.call_args.kwargs['transverse'])

    def test_contraction_detects_phase_error_hidden_by_joint_readout(self):
        target = torch.zeros(4, 40, 40, dtype=torch.long)
        target[::2, 3:37, 8:32] = 1
        target[1::2, 3:37, 14:26] = 1
        perm = [1,0,2,3]
        correct = nn.functional.one_hot(target,4).permute(0,3,1,2).float()*12.
        reversed_view = correct[perm]
        torch.testing.assert_close(bp.biplane(correct, [1.,0.], transverse=True),
                                   bp.biplane(reversed_view, [1.,0.], transverse=True))
        self.assertLess(float(bp.contraction_loss(correct,target)), .001)
        self.assertGreater(float(bp.contraction_loss(reversed_view,target)), 10.)
        self.assertLess(float(bp.contraction_loss(reversed_view,target[perm])), .001)
        with self.assertRaises(ValueError):
            bp.contraction_loss(correct[:3],target[:3])

    def test_contraction_uses_each_pair_and_skips_missing_labels(self):
        logits = torch.randn(6,4,32,32,requires_grad=True)
        target = torch.randint(4,(6,32,32))
        target[3].zero_()
        loss = bp.contraction_loss(logits,target)
        keep = [4,5,0,1]
        torch.testing.assert_close(loss,bp.contraction_loss(logits[keep],target[keep]))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad[keep].flatten(1).norm(dim=-1)>0).all())
        self.assertFalse(logits.grad[2:4].any())

    def test_contraction_uses_final_resolution_and_does_not_change_ef(self):
        net = SimpleNamespace(geometry=torch.tensor([1.,0.]),transverse=True,detail=nn.Identity())
        pred, coarse = torch.ones(2), torch.randn(4,4,16,16)
        z = torch.randn(4,4,32,32,requires_grad=True)
        target = torch.randint(4,(4,32,32))
        batch = [0,1], torch.zeros(2,16,16,16), [16,16], torch.ones(2), torch.zeros(4,16,16), torch.rand(4,32,32), target
        with patch.object(cr, 'forward', return_value=(pred,coarse)), patch.object(cr, 'refine', return_value=z):
            original = cr.losses(net,batch)
            net.contraction = True
            trained = cr.losses(net,batch)
        torch.testing.assert_close(trained[1:],original[1:])
        torch.testing.assert_close(trained[0],original[0]+.15/20*bp.contraction_loss(z,target))

    def test_view_contrast_ignores_mean_and_respects_plane_order(self):
        fit = torch.tensor([[.95,1.],[.8,3.]])
        y = torch.zeros(8,32,32,dtype=torch.long)
        y[:,2:30,6:26] = 1
        y[1,2:30,6:18] = 0
        y[7,2:30,6:14] = 0
        pred = torch.full((2,2),50.,requires_grad=True)
        loss = bp.contrast_loss(pred,y,fit)
        torch.testing.assert_close(loss,bp.contrast_loss(pred+torch.tensor([[8.],[-7.]]),y,fit))
        swap = y.view(2,2,2,32,32).flip(1).flatten(0,2)
        torch.testing.assert_close(loss,bp.contrast_loss(pred.flip(1),swap,fit.flip(0)))
        loss.backward()
        self.assertTrue(float(pred.grad[0,0])<0<float(pred.grad[1,0]))
        torch.testing.assert_close(pred.grad.sum(1),torch.zeros(2))
        with self.assertRaises(ValueError):
            bp.contrast_loss(pred,y[:4],fit)

    def test_view_contrast_only_changes_train_loss_and_unpacks_sorted_cines(self):
        net = nn.Module()
        net.register_buffer('geometry',torch.tensor([1.,0.]))
        ids = [5,0,4,1]
        pred = torch.tensor([48.,37.,64.,44.])
        z = torch.randn(8,4,32,32)
        masks = torch.randint(4,(4,2,32,32))
        labels = torch.tensor([52.,38.,52.,38.])
        fit = torch.tensor([[.7,2.],[.9,1.]])
        def run(p):
            with patch.object(cr,'forward',return_value=(pred[p],z.view(4,2,4,32,32)[p].flatten(0,1))):
                return cr.losses(net,([ids[i] for i in p],torch.zeros(4),None,labels[p],masks[p].flatten(0,1)))
        original = run([0,1,2,3])
        net.register_buffer('contrast_fit',fit,persistent=False)
        updated = run([0,1,2,3])
        self.assertNotIn('contrast_fit',net.state_dict())
        self.assertGreater(float(updated[0]),float(original[0]))
        torch.testing.assert_close(updated[1:],original[1:])
        torch.testing.assert_close(updated,run([3,2,0,1]))

    def test_centered_targets_preserve_patient_ef_and_use_train_only(self):
        gt = torch.zeros(12, 2, 48, 48)
        gt[:,0,2:46,8:40] = 1
        for i,width in enumerate([29,28,27,28,25,24,23,20,21,21,19,17]):
            gt[i,1,4:42,8:8+width] = 1
        ef = torch.tensor([20.,26.,39.,52.,59.,66.])
        data = SimpleNamespace(paths=[Path('training')/str(i) for i in range(12)],
                               masks=gt,labels=ef.repeat_interleave(2))
        targets, fits = bp.centered_view_targets(data)
        self.assertEqual(len(fits),2)
        torch.testing.assert_close(targets.view(-1,2).mean(1),ef)
        self.assertGreater(float((targets-data.labels).abs().max()),.1)
        data.masks = gt.flip(1)
        torch.testing.assert_close(bp.centered_view_targets(data)[0],targets)
        data.masks[0,0] = 0
        with self.assertRaisesRegex(ValueError,'Empty endpoint'):
            bp.centered_view_targets(data)
        data.paths[0] = Path('validation/x')
        with self.assertRaisesRegex(ValueError,'training cases'):
            bp.centered_view_targets(data)

    def test_view_labels_change_only_direct_objective_after_packing(self):
        net = SimpleNamespace(geometry=torch.tensor([1.,0.]))
        ids = [5,0,4,1]
        truth = torch.tensor([50.,40.,50.,40.])
        targets = torch.tensor([36.,44.,0.,0.,55.,45.])
        z = torch.randn(8,4,16,16)
        pred = targets[ids].clone().requires_grad_()
        batch = ids, torch.zeros(4), None, truth, torch.zeros(8,16,16)
        with patch.object(cr,'forward',return_value=(pred,z)), \
                patch.object(cr,'paired_shape',return_value=torch.tensor([40.,50.])):
            original = cr.losses(net,batch)
            adjusted = cr.losses(net,batch,direct_targets=targets)
        self.assertGreater(float(original[2].detach()),0.)
        self.assertEqual(float(adjusted[2].detach()),0.)
        torch.testing.assert_close(original[1],adjusted[1])
        self.assertNotIn('direct_targets',vars(net))

    def test_single_view_fusion_never_reads_the_other_acquisition(self):
        logits = torch.randn(12, 4, 32, 32, requires_grad=True)
        fit = torch.tensor([[.82,-1.], [.78,3.]])
        views = torch.arange(6) % 2
        group = bp.single_view(logits,fit,views)
        lone = bp.single_view(logits[2:4],fit,views[1:2])
        torch.testing.assert_close(lone, group[1:2])
        group[1].backward()
        self.assertFalse(logits.grad[:2].any() or logits.grad[4:].any())
        self.assertTrue((logits.grad[2:4].flatten(1).norm(dim=1)>0).all())
        with self.assertRaises(ValueError):
            bp.single_view(logits[:2], fit, views)

    def test_real_singleton_replay_uses_only_four_chamber(self):
        net = nn.Module()
        net.mono_fit = torch.tensor([[.75,1.], [.9,-2.]])
        net.backbone, net.seg = Backbone(), FourClasses()
        net.refiner, net.ef = Refiner(), TemporalEFReadout(384)
        indices = []
        def batch(ids):
            indices.extend(ids)
            return ids, torch.zeros(1,16,112,112), [16], None, None
        data = SimpleNamespace(paths=[Path('validation')/str(i) for i in range(4)],
                               labels=torch.zeros(4), detail=False,batch=batch)
        rows = dict(single_predictions=np.zeros((2,2)), per_view=np.zeros((2,2)), ef=np.ones(2))
        stats = compare.isolated_four_chamber(net,data,rows)
        self.assertEqual(stats['n'], 2)
        self.assertEqual(indices,[1,3])
        data.paths[1] = Path('testing/other')
        with self.assertRaisesRegex(ValueError,'validation only'):
            compare.isolated_four_chamber(net, data, rows)

    def test_fused_ef_reaches_both_segmentations_and_regressor(self):
        net = nn.Module()
        net.register_buffer('geometry', torch.tensor([.9,-4.]))
        pred = torch.tensor([42.,51.,39.,53.], requires_grad=True)
        z = torch.randn(8, 4, 32, 32, requires_grad=True)
        y = torch.randint(4,(8,32,32))
        ids = [5,0,4,1]
        batch = ids, torch.zeros(4), None, torch.tensor([34.,63.,34.,63.]), y
        with patch.object(cr, 'forward', return_value=(pred, z)):
            ef = cr.losses(net, batch)[2]
            ef.backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertTrue((z.grad.flatten(1).norm(dim=-1)>0).all())
            self.assertTrue((pred.grad.abs()>0).all())
            perm = [1,3,2,0]
            reordered = [ids[i] for i in perm], batch[1], None, batch[3][perm], y
            with patch.object(cr, 'forward', return_value=(pred[perm], z.view(4,2,4,32,32)[perm].flatten(0,1))):
                torch.testing.assert_close(cr.losses(net, reordered)[2], ef)
            net.register_buffer('mono_fit', torch.tensor([[.75,1.], [.9,-2.]]))
            mono = cr.losses(net, batch)[2]
            self.assertNotEqual(mono.detach().item(), ef.detach().item())
            with patch.object(cr, 'forward', return_value=(pred[perm], z.view(4,2,4,32,32)[perm].flatten(0,1))):
                torch.testing.assert_close(cr.losses(net, reordered)[2], mono)

    def test_single_view_choice_is_per_view_and_ignores_grades(self):
        raw = np.array([38.,45.,62.,70.])
        target = raw-1.
        grades = ['Poor','Good','Medium','Good']
        a = single.summarize_view(target,raw,target,grades)
        b = single.summarize_view(target,raw,raw-.2,grades[::-1])
        self.assertEqual(single.choose_view({'2CH':a,'4CH':b}),{'2CH':'fused','4CH':'direct'})
        self.assertAlmostEqual(a['groups']['All']['fused']['mae'],.5)
        self.assertEqual(a['groups']['Good+Medium']['direct']['n'],3)
        np.testing.assert_allclose(a['ci95'],[-.5,-.5])
        with self.assertRaisesRegex(ValueError,'panel'):
            single.summarize_view(target,raw,raw,grades[1:])

    def test_single_view_calls_never_contain_another_cine(self):
        net = nn.Module()
        net.backbone, net.seg = Backbone(), FourClasses()
        net.refiner, net.ef = Refiner(), TemporalEFReadout(384)
        calls = []
        def batch(ids):
            calls.append(ids)
            return ids, torch.zeros(1,16,112,112), [16], None, None
        views = SimpleNamespace(paths=list(range(4)), labels=torch.tensor([32.,32.,50.,50.]),
                                qualities=['Good','Poor','Good','Medium'], detail=False, batch=batch)
        result = single.isolated(net,views,torch.tensor([[.7,2.],[.84,-3.]]))
        self.assertEqual(calls,[[0],[2],[1],[3]])
        self.assertEqual(result['4CH']['groups']['Poor']['direct']['n'],1)
        self.assertEqual(result['2CH']['groups']['Poor'],{})

    def test_native_distances_and_padding(self):
        a = np.zeros((15, 17), bool)
        a[4, 7] = True
        b = np.roll(a, 1, axis=0)
        np.testing.assert_allclose(metrics.distances(a, b, np.array([.5,.25])), [.5,.5])
        self.assertIsNone(metrics.distances(a, b & False, np.ones(2)))
        fg = torch.zeros(2, 4, 112, 112)
        fg[:, 1] = 2
        fg[:, 3, :, :28] = 3
        labels = metrics.native_masks(fg, (200, 100))
        self.assertTrue((labels == 1).all())
        self.assertEqual(labels.shape, (2,200,100))
        sample = metrics.measures(labels[0], labels[1], np.array([.1,.1]))
        summary = metrics.summarize([sample], True)
        self.assertEqual(summary['macro']['dice_pct'], 100)
        self.assertEqual(summary['LA']['empty_surface'], 1)
        self.assertIsNone(summary['LA']['hd95_mm'])

    def test_joint_selection_guards_both_metrics(self):
        base = dict(EF_MAE=5., mDice=90.)
        def passes(ef, d):
            return summary.decision(base, dict(EF_MAE=ef, mDice=d))['eligible']
        self.assertTrue(passes(4.69, 89.98))
        self.assertTrue(passes(5.09, 90.5))
        self.assertTrue(passes(4.8, 89.9))
        self.assertTrue(passes(5.1, 90.3))
        self.assertFalse(passes(4.69, 89.82))
        self.assertFalse(passes(5.11, 90.6))
        self.assertFalse(passes(4.99, 90.2))

    def test_confirmation_requires_two_wins_in_the_same_metric(self):
        ref = dict(EF_MAE=4.,mDice=91.,MYO=88.,A4C_MAE=5.)
        def pair(d, ef=.04, myo=.1):
            return ref, dict(ref,mDice=91.+d, EF_MAE=4.-ef, MYO=88.+myo)
        lucky = confirm.assess([pair(.8),pair(-.02),pair(-.02)])
        self.assertTrue(lucky['mean_change']['eligible'])
        self.assertEqual(lucky['wins']['score_gain'],3)
        self.assertFalse(lucky['promote'])
        repeat = confirm.assess([pair(.32),pair(.35),pair(-.02)])
        self.assertEqual(repeat['supported'],['dice_gain'])
        self.assertTrue(repeat['promote'])
        self.assertFalse(confirm.assess([pair(.3,myo=-.2)]*3)['promote'])
        with self.assertRaises(ValueError):
            confirm.assess([pair(.3)]*2)

    def test_confirmation_is_val_only_and_rejects_changed_recipes_or_seeds(self):
        ref = dict(EF_MAE=4.,mDice=91.,MYO=88.,A4C_MAE=5.)
        arms = dict(W=dict(model='w',val=ref), V=dict(model='v',val=dict(ref, mDice=91.3)))
        initial = dict(arms=arms,balanced=True,baseline='W',selected='V')
        folders = [('w0','v0'),('w1','v1'),('w2','v2')]
        def proto(path, file):
            self.assertEqual(file,'protocol.json')
            return dict(seed=int(path[-1]),code=path,arm=path[0])
        with patch.object(confirm,'read',return_value=initial), patch.object(confirm,'file_hash',return_value='abc'), \
                patch.object(confirm,'select',return_value=initial), patch.object(confirm,'checked',side_effect=proto):
            self.assertEqual(confirm.confirm(None, folders)['checkpoint'],'v')
            with self.assertRaisesRegex(ValueError,'seed was reused'):
                confirm.confirm(None, [folders[0]]*3)
            with self.assertRaisesRegex(ValueError,'Protocol changed'):
                confirm.confirm(None, folders[:2]+[('w2','x2')])

    def test_balanced_selection_protects_both_tasks_and_wall(self):
        base = dict(EF_MAE=4.3, mDice=90.7, MYO=87.5, A4C_MAE=5.55)
        def passes(ef=4.3, dice=90.7, myo=87.5, four=5.55):
            sample = dict(EF_MAE=ef, mDice=dice, MYO=myo, A4C_MAE=four)
            return summary.decision(base, sample, balanced=True)['eligible']
        self.assertTrue(passes(ef=4.15))
        self.assertTrue(passes(dice=90.9))
        self.assertTrue(passes(four=5.15))
        self.assertFalse(passes(four=5.16))
        self.assertFalse(passes(four=5.15, ef=4.39))
        self.assertFalse(passes(four=4.5, ef=4.41))
        self.assertFalse(passes(four=4.5, dice=90.59))
        self.assertFalse(passes(ef=4., myo=87.34))

    def test_balanced_report_plots_both_views_and_myocardium(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = dict(delta=.2, ci95=[-.1,.4])
            rows = dict(all=dict(mae=v, dice_pct=v, MYO=v), **{'4CH':dict(all=dict(single_view_mae=v))})
            lock = dict(balanced=True, baseline='ref', selected='ref', arms={'ref':{},'new':{'model':'abc'}})
            summary.plot_intervals(Path(tmp), lock, {'abc':rows})
            self.assertTrue((Path(tmp)/'val_changes.png').is_file())

    def test_training_overview_exports_warmup_and_does_not_fill_stopped_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arms = {'a':dict(epoch=5,trained=6),'b':dict(epoch=4,trained=5)}
            runs = {name:root/name for name in arms}
            for name,folder in runs.items():
                folder.mkdir()
                summary.table(folder/'history.csv',[dict(epoch=i,loss=1/i,mae=4+i/10,macro=92-1/i,
                                                         score=9+i/20) for i in range(1,arms[name]['trained']+1)])
            lock = dict(arms=arms,selected='a')
            summary.plot_training(root,runs,lock)
            self.assertTrue((root/'training_overview.pdf').is_file())
            raw = (root/'all_epochs.csv').read_text(encoding='utf-8-sig').splitlines()
            self.assertEqual(len(raw),12)
            self.assertEqual(sum('True' in line for line in raw),2)
            arms['b']['trained'] = 8
            with self.assertRaisesRegex(ValueError,'contiguous'):
                summary.plot_training(root,runs,lock)

    def test_structure_report_preserves_phases_and_empty_surfaces(self):
        masks = np.zeros((10, 10), int)
        masks[2:4, 2:4], masks[4:6,3:6] = 1, 2
        sample = metrics.measures(masks, masks, np.array([.1,.1]))
        stats = {k:metrics.summarize([sample]*(200 if k=='all' else 100),True)
                 for k in ('all','ED','ES','2CH','4CH')}
        rows = list(summary.structures('small','VAL',{'native':stats}))
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[2]['undefined_surface_count'], 200)
        self.assertIsNone(rows[2]['HD95_mm'])
        self.assertEqual(rows[4]['frames'], 100)
        stats['ES']['frames'] = 99
        with self.assertRaises(ValueError):
            list(summary.structures('small','VAL',{'native':stats}))

    def test_locked_test_bootstrap_pairs_whole_patients_and_exports_no_rows(self):
        paths = [Path(f'testing/case{i}_{view}.npz') for i in range(50) for view in data.VIEWS]
        frames = [[(1, 1, .7 + j*.01) for j in range(3)] for i in range(200)]
        errors = np.linspace(0, 5, 50)
        views = np.stack((errors+1, errors+2),1)
        pairs = metrics.LockedTestPairs()
        self.assertEqual(pairs.compare(paths, frames, errors, views), {})
        # Improvements in the first half of patients are correlated across their four images.
        new = [[(1, 1, row[2]+(.01 if i<100 else 0)) for row in frame] for i,frame in enumerate(frames)]
        out = pairs.compare(paths, new, errors+.2, views-.1)
        self.assertEqual(set(out), {'mDice','MYO','LV','LA','EF_MAE','A2C_MAE','A4C_MAE'})
        self.assertAlmostEqual(out['mDice']['delta'],.5)
        self.assertAlmostEqual(out['A4C_MAE']['delta'],-.1)
        expected = compare.paired(np.zeros(50),np.arange(50)<25,np.ones(50,bool))
        np.testing.assert_allclose(out['MYO']['ci95'],expected['ci95'])
        np.testing.assert_allclose(out['EF_MAE']['ci95'],[.2,.2])
        self.assertNotIn('case',str(out))
        with self.assertRaisesRegex(ValueError,'order'):
            pairs.compare(paths[2:]+paths[:2],new,errors,views)
        with self.assertRaisesRegex(ValueError,'complete'):
            pairs.compare(paths[:-2],new,errors,views)
        with self.assertRaisesRegex(ValueError,'complete'):
            pairs.compare([Path('validation')/p.name for p in paths],new,errors,views)

    def test_quality_patient_and_acquisition_denominators(self):
        q = ['Good','Poor','Medium','Good','Good','Good']
        first = [True, False, True, False, False, True]
        labels = np.array([40.,55.,30.])
        per = np.array([[42.,43.],[49.,54.],[36.,30.]])
        pred = per.mean(1)
        y = np.arange(16).reshape(4,4)%4
        rows = [metrics.measures(y if i%3 else np.roll(y,1,1), y, np.ones(2)) for i in range(12)]
        byq = metrics.quality_summary(q, first, rows, labels, per, pred)
        idx = {(r['scope'],r['quality']):r for r in byq}
        self.assertEqual(idx['paired_worst','Poor']['patients'],1)
        self.assertEqual(idx['paired_worst','Poor']['frames'],4)
        self.assertEqual(idx['paired_worst','Poor']['EF_MAE'],2.5)
        self.assertEqual(idx['4CH','Poor']['EF_MAE'],3.)
        self.assertEqual(idx['4CH','Poor']['ED'],0.)
        self.assertEqual(idx['4CH','Poor']['ES'],100.)
        self.assertEqual(idx['views_pooled','Good']['patients'],3)
        self.assertEqual(idx['views_pooled','Good']['views'],4)
        self.assertNotIn('EF_MAE',idx['views_pooled','Good'])
        self.assertEqual(idx['2CH','Poor']['patients'],0)
        self.assertNotIn('mDice',idx['2CH','Poor'])
        ef = {'2CH':metrics.regression(labels,per[:,0]),'4CH':metrics.regression(labels,per[:,1]),
              'mean_views':metrics.regression(labels,pred),
              'both_good_or_medium':metrics.regression(labels[1:],pred[1:]),
              'any_poor':metrics.regression(labels[:1],pred[:1])}
        native = {'all':metrics.summarize(rows,True)}
        for i, view in enumerate(('2CH','4CH')):
            native[view] = metrics.summarize([r for j,r in enumerate(rows) if j//2%2==i],True)
        scores = dict(native=native,ef_pp=ef,patients=3)
        quality.validate(byq,scores)
        idx['4CH','Poor']['EF_MAE'] = 0.
        with self.assertRaisesRegex(ValueError,'Quality replay mismatch'):
            quality.validate(byq,scores)
        with self.assertRaises(ValueError):
            metrics.quality_summary(['unknown']+q[1:],first,rows,labels,per,pred)

    def test_quality_report_refuses_an_unmatched_locked_candidate(self):
        pair = dict(split='validation',baseline='ref',sha256='abcd',arms={})
        selection = dict(arms={'a':dict(model='abcd')},selected='a')
        with patch.object(quality,'select',return_value={}), patch.object(quality,'replay_test') as test:
            with self.assertRaises(ValueError):
                quality.resolve(Path('.'),selection,pair)
            test.assert_not_called()
        with self.assertRaises(ValueError):
            quality.resolve(Path('.'),selection,dict(pair,split='testing'))

    def test_quality_export_requires_matching_hash_and_complete_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            lock = dict(baseline='base', selected='new', arms={'base':{}, 'new':{}})
            path = out/'selection.json'
            runner.write_json(path, lock)
            runner.write_json(out/'protocol.json',{'selection':runner.file_hash(path),'selected':'new'})
            rows = [dict(method=name,split=split,scope=scope,quality=grade,patients=8,
                         EF_MAE=4.5, mDice=90.)
                    for name in lock['arms'] for split in ('VAL','TEST')
                    for scope in ('paired_worst','views_pooled','2CH','4CH')
                    for grade in ('All','Good','Medium','Poor','Good+Medium')]
            summary.table(out/'quality.csv', rows)
            runner.mark_done(out,['protocol.json','quality.csv'])
            checked = summary.read_quality(out,path,lock)
            self.assertEqual(len(checked),80)
            summary.plot_quality(out,lock,checked)
            self.assertTrue((out/'quality_test.pdf').is_file())
            retained = dict(lock, balanced=True, selected='base', arms={'base':{},'new':{'score_gain':.1}})
            summary.plot_quality(out, retained, checked)
            self.assertTrue((out/'quality_test.png').is_file())
            summary.table(out/'quality.csv',rows[:-1])
            with self.assertRaisesRegex(ValueError,'Changed quality table'):
                summary.read_quality(out,path,lock)
            runner.mark_done(out,['protocol.json','quality.csv'])
            with self.assertRaisesRegex(ValueError,'coverage mismatch'):
                summary.read_quality(out,path,lock)

    def test_cross_arm_summary_requires_preexisting_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ['summary', '--run', 'base', tmp, '--out', tmp, '--report']
            with patch('sys.argv',args), patch.object(summary,'select',return_value={'selected':'base'}), \
                    patch.object(summary,'report') as run:
                with self.assertRaisesRegex(RuntimeError, 'Missing or changed'):
                    summary.main()
                runner.write_json(Path(tmp)/'selection.json', {'selected':'other'})
                with self.assertRaisesRegex(RuntimeError, 'Missing or changed'):
                    summary.main()
                run.assert_not_called()

    def test_selection_only_opens_development_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            history = folder/'history.csv'
            history.write_text('epoch,score,seconds\n1,8,1\n2,9,2\n', encoding='utf-8')
            protocol = dict(smoke=False, seed=2, source_sha256='src', dev='train-val',
                            split='fixed', train_views=800, val_views=100)
            lock = dict(smoke=False, epoch=1, epochs_trained=2, history_hash=runner.file_hash(history),
                        protocol=runner.digest(protocol), split='validation', score=8., sha256='best')
            data = {'validation.json':dict(score=8.), 'VAL_LOCK.json':lock, 'protocol.json':protocol}
            with patch.object(summary,'checked',side_effect=lambda d,k:data[k]), \
                    patch.object(summary,'row',return_value=dict(EF_MAE=4.,mDice=92.)):
                runner.write_json(folder/'validation.json',data['validation.json'])
                self.assertEqual(summary.select({'base':folder})['selected'],'base')
                lock['epoch'] = 2
                with self.assertRaisesRegex(ValueError,'Unexpected selected epoch'):
                    summary.select({'base':folder})

    def test_no_unlocked_test_and_no_partial_test(self):
        with self.assertRaises(ValueError):
            data.prepare(None, None, 'testing')
        with self.assertRaises(ValueError):
            data.prepare(None, None, 'testing', lock=Path(__file__), limit=1)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out/'history.csv').write_text('epoch\n1\n', encoding='utf-8')
            protocol = dict(smoke=False)
            lock = dict(epoch=1, split='validation', protocol=runner.digest(protocol),
                        name='best_001.pt', history_hash=runner.file_hash(out/'history.csv'),
                        smoke=True, sha256='invalid')
            runner.write_json(out/'VAL_LOCK.json', lock)
            with self.assertRaisesRegex(ValueError, 'Invalid validation lock'):
                runner.restore(None, out, out, protocol)
            runner.write_json(out/'VAL_LOCK.json', dict(lock, smoke=False))
            (out/'best_001.pt').write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError, 'weights changed'):
                runner.restore(None, out, out, protocol)


if __name__ == '__main__':
    unittest.main()
