from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from tools import cardiac_deploy as cd


class DeployTest(unittest.TestCase):
    def test_resume_and_lock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'base'/cd.NAME
            for p in ('ckpt', 'result'):
                (path/p).mkdir(parents=True)
            plan = dict(deploy=cd.protocol())
            identity = cd.digest(plan)
            rows = []
            rng = torch.get_rng_state()

            def record(i, v, commit=True):
                r = dict(epoch=i, val={k:dict(auc=v) for k in cd.TASKS})
                state = dict(model={'x':torch.tensor(i)}, identity=identity)
                cd.observe(path, state, r)
                if commit:
                    cd.core.save(path/'result'/f'ft_{i:04d}.json',r)
                    rows.append(r)
                return r

            for i, v in enumerate([.6,.8,.9],1):
                record(i,v)
            old = rows[-1]['deploy']
            partial = record(4,.85,False)
            cd.load(path/'ckpt'/('window_%d.pt'%old['slot']),old['sha'],identity,3)
            self.assertEqual(record(4,.85)['deploy']['epoch'],partial['deploy']['epoch'])
            record(5,.8)  # Same window score; keep epoch 4.
            record(6,.7)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertFalse(cd.selection(rows,4)['enabled'])
            lock = dict(identity=identity, pretraining={}, finetuning=dict(epoch=6))
            cd.freeze(root,plan,lock,rows)
            cd.freeze(root,plan,lock,rows)
            choice = cd.read(root/'DEPLOY_SELECTION.json')
            self.assertTrue(choice['enabled'])
            self.assertEqual(choice['window']['epoch'],4)
            p = root/'deploy/base'/cd.NAME
            chosen = cd.read(p/'result/VAL_LOCK.json')
            state = cd.load(p/'ckpt/ft_selected.pt',chosen['finetuning']['sha'],chosen['identity'],4)
            self.assertEqual(state['x'].item(),4)

    def test_gate(self):
        base = dict(ASD=.8,PAH=.8)
        self.assertTrue(cd.improves(dict(ASD=.83,PAH=.8),base))
        self.assertFalse(cd.improves(dict(ASD=.9,PAH=.799),base))
        self.assertFalse(cd.improves(dict(ASD=.814,PAH=.815),base))

    def test_disabled_only_records_decision(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(deploy=cd.protocol())
            lock = dict(identity=cd.digest(plan),finetuning=dict(epoch=1))
            rows = [dict(epoch=i,val={k:dict(auc=.8) for k in cd.TASKS}) for i in range(1,4)]
            rows[-1]['deploy'] = dict(epoch=3,score=cd.window(rows))
            cd.freeze(root,plan,lock,rows)
            self.assertFalse(cd.read(root/'DEPLOY_SELECTION.json')['enabled'])
            self.assertFalse((root/'deploy').exists())
