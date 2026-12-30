import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tools import gems_pair_read as p


class PairRead(unittest.TestCase):
    def test_beats_and_ratio(self):
        x = [(.12+.04*np.cos(t*np.pi/10),.5,1.) for t in range(120)]
        actual = []
        pair = p.bi.beats(x,30,accepted=actual)
        np.testing.assert_array_equal(pair,p.bi.beats(x,30))
        self.assertGreater(len(actual),2)
        samples = [(np.array([[a,.5],[b,.4]]),4.,2.) for a,b in [(4,1),(6,3),(8,2)]]
        old = np.median([r[0] for r in samples],axis=0)
        f = p.features(old,samples)
        np.testing.assert_allclose(f,[np.log(4),np.log(3/4),0,np.log(.5)])
        model = dict(mean=f,scale=np.zeros(4),beta=np.ones(4),bias=0.)
        new = p.substitute(old,f,model)
        self.assertAlmostEqual(p.bi.proxy([old,new]),100*(1-.5/.4/12))
        self.assertIs(p.substitute(old,None,model),old)
        samples[0] = (samples[0][0],np.nan,1)
        self.assertIsNone(p.features(old,samples))
        model['bias'] = -10
        self.assertEqual(p.corrected(f,model),0)

    def test_group_weight_and_penalty(self):
        groups = [[[(i,np.array([i,0.,1.,0.]),2*i+1)]*2] for i in range(10)]
        fit = p.fit(groups)
        self.assertAlmostEqual(fit['beta'][0],np.std(np.arange(10))/1.1)
        self.assertAlmostEqual(fit['bias'],5.5)
        self.assertEqual(fit['scale'][1:],[0.,0.,0.])
        self.assertAlmostEqual(p.corrected(np.array([4.5,5.,9.,1.]),fit),10.)
        self.assertEqual(sorted(np.concatenate(p.folds(10))),list(range(10)))
        before = p.oof(groups)
        groups[0] *= 5
        np.testing.assert_allclose(p.fit(groups)['beta'],fit['beta'])
        self.assertAlmostEqual(p.oof(groups)['ridge'],before['ridge'])
        self.assertLess(before['ridge'],before['old'])

    def test_record_fallback(self):
        with tempfile.TemporaryDirectory() as d, patch.object(p.u.data,'PRIVATE',Path(d)):
            t = Path(d)/'targets'
            t.mkdir()
            np.save(t/'ef_pct.npy',[50.,50.])
            rec = [dict(key=str(i),has_consistent_ef=True,source_row0=i,
                        views={v:dict(cine=k) for v,k in zip(p.VIEWS,ids)})
                   for i,ids in enumerate(['ab','c'])]
            (t/'cycles.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rec))
            cache = {k:(torch.tensor(52.),v,np.array([[.2,.4],[.1,.4]]),np.zeros(4))
                     for k,v in zip('abc',p.VIEWS*2)}
            model = dict(mean=np.zeros(4),scale=np.ones(4),beta=np.zeros(4),bias=.35)
            a,b = p.compare([dict(key=k,group=0) for k in cache],cache,model,dict(slope=1,intercept=0))
            self.assertEqual(a['direct'],b['direct'])
            self.assertEqual((a['records'],b['covered_records'],b['covered']),(2,1,0))
            self.assertTrue(p.gate(b,a,10))
            self.assertFalse(p.gate(b,a,1))
            p.replay(a,a)
            with self.assertRaises(AssertionError):
                p.replay(a,b)

    def test_isolation(self):
        with tempfile.TemporaryDirectory() as d, patch.object(p.q,'FS',Path(d)), \
                patch.object(p,'ROOT',Path(d)/'trial'), patch.object(p,'PRIOR',Path(d)/'missing'):
            p.isolated()
            with self.assertRaises(FileNotFoundError):
                p.previous()
            p.ROOT.mkdir()
            (p.ROOT/'test.json').touch()
            with self.assertRaises(AssertionError):
                p.isolated()
