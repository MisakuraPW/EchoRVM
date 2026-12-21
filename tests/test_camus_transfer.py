import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from research_pipeline import camus_transfer as cr
from research_pipeline import camus_transfer_data as data
from research_pipeline import camus_transfer_metrics as metrics
from research_pipeline.ar_jf import Refiner
from tests.test_ar_jm import Backbone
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
