import copy
import os
from pathlib import Path
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from models.ef_readout import TemporalEFReadout
from research_pipeline import ar_night as night,ar_jc,ar_je
from tools.overnight_jr import owner


class Night(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_revise_once(self):
        net = nn.Module()
        net.ef = TemporalEFReadout(384).eval()
        plain = copy.deepcopy(net.ef)
        night.attach(net,'JRevCarry')
        with torch.no_grad():
            net.ef.revision.copy_(torch.tensor([-.5,.2,-.3]))
        stream = ar_jc.Stream(net.ef,'projected',ar_jc.positions(net.ef),balanced=False)
        online = ar_je.Online(net.ef,'all')
        old = ar_je.Online(plain,'all')
        for t in range(18):
            desc = torch.randn(3,8,384)
            a = stream.push(desc)
            b = online.push(desc.repeat_interleave(2,1))
            c = old.push(desc.repeat_interleave(2,1))
            if t<3:
                self.assertIsNone(a)
                continue
            torch.testing.assert_close(a,b,rtol=0,atol=1e-4)
            torch.testing.assert_close(old.history.mean,online.history.mean)
            torch.testing.assert_close(old.history.log_z,online.history.log_z)
            if t<5:
                torch.testing.assert_close(c,b)
        b.sum().backward()
        self.assertTrue((net.ef.revision.grad.abs()>0).all())

    def test_carry(self):
        head = nn.Linear(384,48)
        obs = night.Carry(head)
        prev = torch.randn(1,1,384,requires_grad=True)
        current = torch.randn_like(prev)+.1*prev
        obs(current,48,[0])
        labels = torch.ones(2,6,6)
        labels[1,:,3:] = 0
        loss,n = obs.loss([dict(mask=labels,targets=(16,49),nframes=51)])
        self.assertEqual(n,1)
        loss.backward()
        self.assertGreater(float(prev.grad.norm()),0)
        for a in (15,48):
            self.assertEqual(obs.loss([dict(mask=labels,targets=(a,49),nframes=51)]),(None,0))

    def test_shape_guard_recover(self):
        logits = torch.randn(2,2,8,8,requires_grad=True)
        row = dict(mask=torch.ones(2,8,8),targets=(1,2))
        night.shape(logits,[row]).backward()
        self.assertTrue((logits.grad.abs().flatten(1).sum(1)>0).all())
        y = torch.tensor([50.,64.],requires_grad=True)
        night.guard([y],[dict(ef=50.)]).backward()
        self.assertGreater(y.grad[1],0)
        import unittest.mock as mock
        sample = dict(patient='toy',video=torch.rand(128,1,8,8),nframes=128)
        data = object.__new__(night.Recover)
        data.base = SimpleNamespace(epoch=SimpleNamespace(value=0))
        with mock.patch.object(night.jo.Origins,'__getitem__',return_value=sample):
            before = sample['video'].clone()
            for i in range(40):
                data.base.epoch.value=i
                after = data[0]
                if after['blurred']>=0:
                    break
            self.assertEqual(int((after['video']!=before).view(8,-1).any(1).sum()),1)
            torch.testing.assert_close(after['video'][48:],before[48:])

    @unittest.skipUnless(Path('/proc/self/stat').exists(),'Linux server')
    def test_pid_identity(self):
        start = int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        self.assertTrue(owner(os.getpid(),start,Path.cwd()))
        self.assertFalse(owner(os.getpid(),start+1,Path.cwd()))
