import copy
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_jm, ar_je, ar_t1 as t1
from tests.test_ar_jm import Backbone, Segment
from tools import run_ar_t1 as runner


class T1Tests(unittest.TestCase):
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
        self.net.eval().requires_grad_(False)

    def test_real_offset_and_unchanged_augmentation_seed(self):
        path = Path(__file__)
        cases = [dict(patient=str(n), frames=n, path=str(path), source_mtime_ns=path.stat().st_mtime_ns)
                 for n in range(64, 258)]
        shifted = runner.Shifted(cases, 192, 'A4')
        original = runner.je.Prefix(cases, 192, 'A4')
        self.assertEqual(shifted.lengths, original.lengths)
        self.assertEqual(shifted.starts[::-1], runner.Shifted(cases[::-1], 192).starts)
        with patch.object(runner.je, 'frames', side_effect=lambda *a: a):
            for i, case in enumerate(cases):
                ref = original[i]
                actual = shifted[i]
                self.assertEqual(ref[2:], actual[2:])
                slack = min(15, case['frames'] - ref[2])
                self.assertTrue(1 <= actual[1] <= slack if slack else actual[1] == 0)
        with self.assertRaises(ValueError):
            runner.Shifted(cases, 128, fixed=7)
        self.assertGreater(shifted.audit()['shifted'], 0)

    def test_ragged_patient_mean_and_both_gradients(self):
        lengths = [4, 9, 6]
        target = torch.tensor([30., 50., 70.])
        x = torch.randn(3, 2, 9, 16, 384, requires_grad=True)
        for i, n in enumerate(lengths):
            with torch.no_grad():
                x[i, :, n:] = torch.nan
        def independent(v):
            stream = ar_je.Online(self.net.ef, 'all')
            return torch.stack([stream.push(c[None]) for c in v][3:]).flatten()
        ref = []
        for i, n in enumerate(lengths):
            a, b = [independent(v[:n]) for v in x[i]]
            ref.append(((a-target[i]).abs().mean()+(b-target[i]).abs().mean())/2
                       + .1*nn.functional.smooth_l1_loss(a,b))
        actual = t1.paired_loss(self.net.ef, x, lengths, target)
        torch.testing.assert_close(actual, torch.stack(ref).mean())
        torch.testing.assert_close(actual, t1.paired_loss(self.net.ef, x.flip(1), lengths, target))
        grad = torch.autograd.grad(actual, x)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(torch.stack(ref).mean(), x)[0])
        for i, n in enumerate(lengths):
            self.assertEqual(grad[i, :, n:].count_nonzero(), 0)
            self.assertTrue((grad[i, :, :n].abs().flatten(1).sum(1) > 0).all())

    def test_shared_full_mass_masks_unequal_eos_and_no_double_encode(self):
        net = self.net
        net.backbone, net.seg, net.refiner = Backbone(), Segment(), ar_jm.Refiner()
        net.eval()
        heads = {k: copy.deepcopy(net.ef) for k in t1.ARMS}
        with torch.no_grad():
            heads['EPair'].regress[-1].bias.add_(.1)
        batch = []
        for n in [31, 95, 96, 128]:
            video = torch.rand(n,3,112,112)
            padded = torch.cat((video, video[-1:].expand((-n)%16,-1,-1,-1)))
            batch.append(dict(video=padded, nframes=n, targets=(0,n-1)))
        with patch.object(net.backbone, 'stream_clip', wraps=net.backbone.stream_clip) as spy:
            results, masks = t1.shared_batch(net, heads, batch)
            self.assertEqual(spy.call_count, 8)
        old, seg, alt = ar_jm.packed(net, batch, alt_head=heads['EPair'])
        self.assertTrue(torch.equal(masks, seg))
        for i, sample in enumerate(batch):
            for k in results:
                y = results[k][i]
                if sample['nframes'] < 64:
                    self.assertIsNone(y)
                else:
                    self.assertEqual(len(y), sample['nframes']//16-3)
                    self.assertTrue(torch.equal(y, (alt if k=='EPair' else old)[i]))
        self.assertEqual(runner.mirror(net, heads, batch[-1]['video'][None])['mask_disagreements'], 0)

    def test_real_head_training_and_resume(self):
        n = 5
        cache = dict(tokens=torch.randn(n,2,9,16,384), lengths=[6,4,9,8,8],
                     target=torch.arange(n).float()+40)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            p = dict(smoke=True)
            before = runner.je.signature(self.net)
            for arm in t1.ARMS:
                lock = runner.fit(self.net, cache, cache, arm, dest, dest, p)
                self.assertEqual(lock, runner.fit(self.net, cache, cache, arm, dest, dest, p))
                self.assertEqual(lock['epoch'], 1)
                with self.assertRaises(ValueError):
                    runner.fit(self.net, cache, cache, arm, dest, dest, dict(smoke=False))
            self.assertEqual(before, runner.je.signature(self.net))
            a,b = [runner.rows(dest/(k+'.csv'))[0] for k in t1.ARMS]
            self.assertEqual(a['order_sha'], b['order_sha'])
            self.assertEqual(int(b['reads']), 2*int(a['reads']))
            self.assertEqual(a['updates'], b['updates'])
            self.assertFalse((dest/'TEST_LOCK.json').exists())

    def test_selection_only_uses_locked_metrics(self):
        full = {}
        groups = {}
        for name in ['all','under50','50plus']:
            groups[name] = dict(M=dict(JR=4., EPair=3.95, EShift=3.96))
        for arm, instant in zip(t1.ARMS, [3.97,3.96]):
            base = {k: dict(mae=4.) for k in ['instant','first','last_real','mean_all']}
            full[arm] = {'all': {'JR': base, arm: dict(base,instant=dict(mae=instant))}}
        self.assertEqual(t1.decide(full,groups)['selected'], 'EPair')
        groups['under50']['M']['EPair'] = 4.11
        self.assertEqual(t1.decide(full,groups)['selected'], 'EShift')
        full['EShift']['all']['EShift']['last_real'] = dict(mae=4.02)
        self.assertIsNone(t1.decide(full,groups)['selected'])

    def test_holdout_guard_and_output_isolation(self):
        with tempfile.TemporaryDirectory() as d, patch.object(runner.jm, 'heldout') as held:
            dest = Path(d)
            with self.assertRaises(FileNotFoundError):
                runner.formal_test(None, None, None, {}, {}, dest, {}, dest)
            with self.assertRaises(ValueError):
                runner.evaluate(None, {}, [], {}, dest, 'test', {}, True)
            held.assert_not_called()
        records = []
        for i, n in enumerate([64,128,135,192,256]):
            records.append((str(i), n, 32.+10*i, {k: [40.]*(n//16-3) for k in runner.SYSTEMS}))
        full, groups, table = runner.assemble(records, False)
        self.assertFalse(table)
        self.assertEqual(groups['128']['all']['n'], 4)
        self.assertEqual(full['EPair']['all']['n'], 5)
        self.assertTrue(np.isfinite(full['EShift']['all']['EShift']['instant']['mae']))
        records[0][-1]['EPair'].append(40.)
        with self.assertRaises(ValueError):
            runner.assemble(records, False)

    def test_formal_lock_and_archive_allowlist(self):
        with tempfile.TemporaryDirectory() as d, patch.object(runner.jm, 'heldout') as held, \
                patch.object(runner, 'evaluate') as evaluate:
            dest = Path(d)/'fake'
            dest.mkdir()
            for name in runner.FORMAL:
                runner.write_json(dest/name, {})
            (dest/'test.json').unlink()
            locks = {}
            for arm in t1.ARMS:
                path = dest/(arm+'.pt')
                runner.write_json(path, {})
                locks[arm] = dict(sha256=runner.file_hash(path))
            runner.write_json(dest/'protocol.json', dict(smoke=False, JR=dict(JR='bundle')))
            runner.write_json(dest/'TEST_LOCK.json', dict(JR='wrong', heads=locks))
            with self.assertRaises(ValueError):
                runner.formal_test(None, None, None, {}, {}, dest, locks, dest)
            held.assert_not_called()
            runner.write_json(dest/'TEST_LOCK.json', dict(JR='bundle', heads=locks))
            runner.formal_test(None, None, None, {}, {}, dest, locks, dest)
            held.assert_called_once()
            evaluate.assert_called_once()
            runner.write_json(dest/'test.json', {})
            runner.mark_done(dest, runner.FORMAL)
            runner.archive(dest)
            runner.archive(dest)
            with tarfile.open(Path(d)/'fake_pure.tgz') as package:
                self.assertEqual(set(package.getnames()), {*runner.FORMAL, 'DONE.json'})
            runner.write_json(dest/'val.json', dict(changed=True))
            with self.assertRaises(RuntimeError):
                runner.archive(dest)
