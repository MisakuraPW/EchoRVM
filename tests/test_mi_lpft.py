import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from tools import mi_lpft as lp


class LPFTTest(unittest.TestCase):
    def test_case_average_and_fold(self):
        generator = torch.Generator().manual_seed(9)
        model = torch.nn.ModuleDict({'NSTEMI': torch.nn.Linear(384, 1),
                                     'backbone': torch.nn.Linear(2, 2)})
        model['backbone'].bias.requires_grad_(False)
        before = model['backbone'].weight.detach().clone()
        cases = [[dict(case=i, cls={'NSTEMI': i % 2},
                       z=torch.randn(1, 384, generator=generator)+i%2)
                  for _ in range(1+i%3)] for i in range(16)]
        def forward(net, r, epoch):
            self.assertEqual(epoch, 0)
            self.assertFalse(torch.is_grad_enabled() or net.training)
            return (r['z'],)
        with patch.object(lp.core, 'trajectory', forward):
            report = lp.initialize(model, cases)
        self.assertEqual(report['views'], 31)
        self.assertGreater(report['grad_norm'], 0)
        self.assertLess(report['equivalence_max'], 1e-5)
        self.assertTrue(torch.equal(before, model['backbone'].weight))
        self.assertTrue(model['backbone'].weight.requires_grad)
        self.assertFalse(model['backbone'].bias.requires_grad)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        x = torch.stack([torch.cat([r['z'] for r in g]).mean(0) for g in cases])
        z = (x-x.mean(0))/report['scale']
        self.assertAlmostEqual(z.square().sum(1).mean().item(), 1, places=5)

    def test_invalid(self):
        with self.assertRaises(AssertionError):
            lp.fit_affine(np.ones((4, 384)), [0, 0, 1, 1])
        with self.assertRaises(AssertionError):
            lp.fit_affine(np.eye(4, 384), [0]*4)

    def test_synthetic_split_order(self):
        splits = {s: [dict(key=str(i), case=i, cls={'NSTEMI': i % 2}) for i in range(n)]
                  for s, n in zip(lp.data.SPLITS, (579, 68, 74))}
        summary = {s: dict(cases=len(items)) for s, items in splits.items()}
        stamp = dict(sha='fake', identity='fixture')
        scores = dict(joint_loss=dict(mean=.9, n=68), NSTEMI=dict(n=68, accuracy=.5, auc=.7))
        seen = []

        def cases(_, rows):
            split = next(k for k, v in splits.items() if v is rows)
            if split == 'test':
                self.assertTrue((dest/'formal/result/VAL_LOCK.json').exists())
            seen.append(split)
            return [[r] for r in rows]

        def train(net, tr, val, root, smoke, identity):
            lp.core.save(root/'result/ft_0001.json', dict(epoch=1, val=scores))
            return dict(epoch=1, sha='fake')

        with TemporaryDirectory() as folder:
            root = Path(folder)/'unified'
            dest = Path(folder)/'lpft'
            (root/'ssl/result').mkdir(parents=True)
            lp.core.save(root/'ssl/result/plan.json', dict(split={
                lp.NAME: lp.digest([r['key'] for r in splits['train']])}))
            with patch.multiple(lp, source=lambda _: stamp, load=lambda *a: {},
                                initialize=lambda *a: {}, baseline=lambda *a: (lp.metrics(scores), 'ref')), \
                 patch.multiple(lp.data, cohorts=lambda _: splits, summary=lambda _: summary,
                                video=lambda r: None), \
                 patch.multiple(lp.core, cases=cases, train=train, file_hash=lambda p: lp.core.SHA,
                                load_final_model=lambda *a: (torch.nn.Identity(), None, None),
                                heads=lambda net, name: net, evaluate=lambda *a: dict(
                                    joint_loss=dict(mean=.9, n=74), NSTEMI=dict(scores['NSTEMI'], n=74))):
                lp.run(root, dest, True)
                self.assertEqual(seen, ['train'])
                lp.run(root, dest, False)
                lp.run(root, dest, False)
                self.assertEqual(seen, ['train', 'train', 'val', 'test'])

    def test_gate_and_raw_scale(self):
        old = lp.metrics({'NSTEMI': dict(auc=.7, n=68, accuracy=.6),
                          'joint_loss': dict(mean=1, n=68)})
        self.assertEqual(old['bce'], .693)
        self.assertTrue(lp.qualifies(dict(auc=.72, bce=.703), old))
        self.assertTrue(lp.qualifies(dict(auc=.7, bce=.663), old))
        self.assertFalse(lp.qualifies(dict(auc=.73, bce=.704), old))
        self.assertFalse(lp.qualifies(dict(auc=.69, bce=.64), old))
