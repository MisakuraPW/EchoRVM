from pathlib import Path
import unittest
from tools import unified_queue as q, unified_cr as u


class UnifiedTest(unittest.TestCase):
    def test_public(self):
        self.assertEqual(set(u.PUBLIC),{'dynamic','CAMUS',q.CARD,q.MI})
        a = u.batches(sum(u.PUBLIC.values()),1)
        self.assertEqual(len(a),163)
        self.assertEqual(set(map(len,a)),{63,64})
        self.assertEqual(sorted(sum(a,[])),list(range(10375)))
        self.assertNotEqual(a,u.batches(10375,2))

    def test_short(self):
        for t in range(1,133):
            j,k = u.interval(t,101,1)
            self.assertTrue(0<=j and j+k<=t)
            self.assertEqual(k,t if t<16 else min(64,t//16*16))

    def test_queue(self):
        tasks = list(q.schedule(Path('/u'),Path('/p')))
        self.assertEqual([k for k,d,c in tasks],['ssl',q.CARD,'SpatialExit',q.LV,'Stable','Detail','Bi',q.MI])
        self.assertEqual(len(set(d for k,d,c in tasks)),8)
        for k,d,c in tasks:
            if c[0]!='unified_cr':
                self.assertIn('--unified',c)
