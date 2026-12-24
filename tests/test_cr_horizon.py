from types import SimpleNamespace
import unittest

import torch
from models.ef_readout import TemporalEFReadout
from tools import diagnose_cr_horizon as c


class State:
    def stream_clip(self, clip, state):
        x = clip if state is None else clip + state * .5
        return dict(final_state=x, frame_outputs=x[:, None].expand(-1, 16, -1, -1))


class Horizon(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)
        torch.set_num_threads(1)
        self.net = SimpleNamespace(backbone=State(), ef=TemporalEFReadout(384).eval())
        self.clips = list(torch.randn(8, 3, 1, 384))
        self.bank = (torch.zeros(384), torch.eye(384))

    def test_suffix_and_single_projection(self):
        x = self.clips[:4]
        full = c.advance(self.net, x)[0]
        control = c.histories(self.net, x, full, self.bank)
        torch.testing.assert_close(control['L4'], full)
        torch.testing.assert_close(control['L1'], x[-1])
        torch.testing.assert_close(control['L2'], x[-1] + .5 * x[-2])
        torch.testing.assert_close(control['K32'][:, :, :32], full[:, :, :32])
        self.assertEqual(control['K32'][:, :, 32:].count_nonzero(), 0)

    def test_fixed_reader_does_not_mutate(self):
        reader = c.ar_jc.Stream(self.net.ef, 'projected', c.ar_jc.positions(self.net.ef), balanced=False)
        state, _ = c.advance(self.net, self.clips[:4], reader=reader)
        original = reader.h
        suffix = self.clips[4:]
        other = c.fork(reader)
        _, pred = c.advance(self.net, suffix, state, other)
        self.assertIs(reader.h, original)
        self.assertEqual(reader.count, 1)
        self.assertEqual(other.count, 5)
        result = c.ef_replay(self.net, self.clips, self.bank)
        torch.testing.assert_close(result['full'], torch.stack(pred, 1))
        self.assertTrue(torch.equal(result['full'], result['L4']))
        self.assertFalse(torch.equal(result['full'], result['L1']))

    def test_paired_patient_weighting(self):
        rows = [dict(case='a', full=91, L1=90), dict(case='b', full=90, L1=90),
                dict(case='b', full=94, L1=94)]
        report = c.effects(rows, 'seg', ['L1'])
        self.assertEqual(report['cases'], 2)
        self.assertEqual(report['comparisons']['L1']['delta'], -.5)

    def test_basis_centered(self):
        x = torch.randn(200, 10) * torch.arange(10)
        mean, p, s = c.basis(x)
        torch.testing.assert_close(x, c.compress(x, (mean, p), 10))
        self.assertLessEqual(float(s[0]), float(s[-1]))
        self.assertAlmostEqual(float(s[-1]), 1.)

    def test_same_incoming_state_and_frame_range(self):
        ef = [dict(case=k, end=t, target=60, full=61, L1=64) for t in (80, 96) for k in 'ab']
        seg = [dict(case=k, f=t, full=94, L1=93) for k, t in [('a', 64), ('a', 79), ('b', 80), ('c', 68)]]
        m = c.matched_junction(ef, seg, ['L1'])
        self.assertEqual(m['ef']['observations'], 1)
        self.assertEqual(m['seg']['cases'], 1)
        self.assertEqual(m['seg']['observations'], 2)
        self.assertEqual(m['ef']['comparisons']['L1']['delta'], 3)
