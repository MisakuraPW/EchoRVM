import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from tools import gems_adapt as g


class AdaptTests(unittest.TestCase):
    def test_cli_and_stop_before_incomplete_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with patch.object(g.q,'FS',p), patch.object(g.q,'PRIVATE',p), patch.object(g.q,'sha',return_value='invalid'):
                with patch.object(sys,'argv',['tools/gems_adapt.py','preflight']):
                    with self.assertRaises(AssertionError):
                        runpy.run_path(sys.argv[0], run_name='__main__')
                modules = {'fcntl': MagicMock()} if sys.platform=='win32' else {}
                with patch.dict(sys.modules,modules),patch.object(g.q,'LOCK',p/'queue.lock'),patch.object(sys,'argv',['tools/gems_adapt.py','run']):
                    (p/'queue.lock').touch()
                    with self.assertRaises(FileNotFoundError):
                        runpy.run_path(sys.argv[0],run_name='__main__')
                self.assertEqual(list(p.iterdir()),[p/'queue.lock'])

    def test_training_only(self):
        train = [dict(group=i//2,key=str(i),path=Path(str(i))) for i in range(324)]
        ref = g.data.summary({'train':train})
        meta = {'split':ref,'files':dict.fromkeys(['groups.jsonl','index.jsonl'],g.u.GEMS)}
        def sha(p):
            return '72a3c4a2d98de2a6f0c1a8dbd2ddfe98fa40260a7b0b3696a514df7f7ce61206' if p.name=='plan.json' else g.u.GEMS
        with patch.object(g.data,'cohorts',return_value=dict(train=train)) as rows, \
             patch.object(g.q,'sha',side_effect=sha), patch.object(g,'read',return_value=meta), \
             patch.object(g,'TRAIN_SHA',ref['train']['split_sha']), patch.object(g.data,'labels',side_effect=AssertionError), \
             patch.object(g.data,'video',side_effect=AssertionError), patch.object(g.data,'PRIVATE'):
            self.assertIs(g.manifest(),train)
            rows.assert_called_once_with(g.NAME,images_only=True)
            train[0]['key']='bad'
            with self.assertRaises(AssertionError):
                g.manifest()

    def test_schedule_and_resume(self):
        rows = [(g.NAME,range(i%98+1)) for i in range(324)]
        rates = []
        for epoch in range(1,81):
            self.assertEqual(list(map(len,g.u.batches(324,epoch))),[54]*6)
            rates.extend(g.schedule(epoch,j) for j in range(6))
            samples = g.exposure(rows,epoch)
            self.assertEqual(sorted(i for i,_,_ in samples),list(range(324)))
            for i,s,n in samples:
                self.assertTrue(s+n<=len(rows[i][1]) and n<=64 and (n<16 or n%16==0))
        self.assertEqual(len(rates),480)
        self.assertAlmostEqual(max(rates),2e-5)
        self.assertLess(rates[-1],1e-9)
        net = torch.nn.Linear(1,1)
        opt = torch.optim.AdamW(net.parameters())
        net(torch.ones(1,1)).sum().backward()
        opt.step()
        state = dict(identity='a',micro=18,epoch=1,model=net.state_dict(),optimizer=opt.state_dict(),
                     history=[dict(epoch=1,order=g.digest(g.exposure(rows,1)))])
        clone = torch.nn.Linear(1,1)
        optim = torch.optim.AdamW(clone.parameters())
        g.restore(state,'a',18,rows,clone,optim)
        torch.testing.assert_close(net.weight,clone.weight)
        self.assertEqual(optim.state[clone.weight]['step'],1)
        for identity,micro in [('b',18),('a',9)]:
            with self.assertRaises(AssertionError):
                g.restore(state,identity,micro,rows,clone,optim)
        state['history'][0]['order']='different'
        with self.assertRaises(AssertionError):
            g.restore(state,'a',18,rows,clone,optim)

    def test_interrupted_adaptation(self):
        rows = [(g.NAME,range(64)) for _ in range(324)]
        def cpu_state(*args):
            net = torch.nn.Linear(1,1)
            return net,torch.optim.AdamW(net.parameters())
        def stream(rows,groups,epoch,workers):
            for b in groups:
                yield None,[(i,*g.u.interval(64,i,epoch)) for i in b]
        plan = {'parent':'mock'}
        with tempfile.TemporaryDirectory() as tmp, patch.object(g,'ROOT',Path(tmp)), \
             patch.object(g,'train_state',cpu_state),patch.object(g.u,'stream',stream), \
             patch.object(g,'protocol',return_value=plan), patch.object(g,'manifest',return_value=[]), \
             patch.object(g,'update',side_effect=[(1.,2.)]*30+[RuntimeError('interrupt')]),patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError,'interrupt'):
                g.adapt(rows,plan,18)
            with patch.object(g,'update',return_value=(1.,2.)) as update:
                lock = g.adapt(rows,plan,18)
                self.assertEqual(update.call_count,450)
                self.assertEqual(lock['epoch'],80)
                self.assertEqual(g.adapt(rows,plan,18),lock)
                self.assertEqual(update.call_count,450)
            (Path(tmp)/'adapt/ckpt/epoch_0080.pt').write_bytes(b'bad')
            with self.assertRaises(AssertionError):
                g.adapted_source(Path(tmp))

    def test_isolation_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'adapt'
            root.mkdir()
            with patch.object(g.q,'FS',Path(tmp)),patch.object(g,'ROOT',root):
                g.isolated()
                (root/'stale.pt').touch()
                with self.assertRaises(AssertionError):
                    g.isolated()
        old = dict(direct=4,fusion=4,native=.93)
        new = dict(direct=4.1,fusion=3.8,native=.9285)
        self.assertTrue(g.gate(new,old))
        for key,value in [('direct',4.11),('fusion',3.81),('native',.9284)]:
            self.assertFalse(g.gate(dict(new,**{key:value}),old))
