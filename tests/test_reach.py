import unittest
from research_pipeline.ar_reach import Reach,interval,first,jo


class Data:
    train = True
    cases = [dict(frames=n) for n in (256,135,77,72,192,48)]
    records = [(str(i),ts,None,None) for i,ts in enumerate(
        [(100,150),(18,40),(4,56),(7,70),(),(5,45)])]
    labels = [60.]*5+[None]

    def __len__(self):
        return len(self.records)

    def stats(self):
        return dict(targets=10)


class ReachTest(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(interval(256,(150,100),True),(87,100))
        self.assertEqual(interval(256,(100,157),True),(78,100))
        self.assertEqual(interval(135,(18,40),True),(0,7))
        self.assertEqual(interval(72,(7,70),True),None)
        self.assertIsNone(interval(134,(10,20),True))
        self.assertIsNone(interval(250,(55,55),True))
        self.assertIsNone(interval(250,(55,65),False))
        self.assertIsNone(interval(250,(),True))
        self.assertEqual(first(256,(100,150),True,87),64)
        self.assertEqual(first(256,(100,150),True,86),80)
        self.assertEqual(first(256,(100,150),True,0),0)

    def test_preserve(self):
        data = Data()
        ref,test = jo.Origins(data),Reach(data)
        for epoch in range(10):
            a,b = ref.audit(epoch),test.audit(epoch)
            self.assertEqual(a['ef_reports'],b['ef_reports'])
            self.assertEqual(a['traces'],b['traces'])
            for k in ['origin_hist','jo_to_reach_first']:
                self.assertEqual(sum(map(int,b[k].split(','))),len(test))
            self.assertEqual(b['reach_gt15'],int(ref.start(0,epoch)>0))
            for i in range(len(test)):
                old,s = ref.start(i,epoch),test.start(i,epoch)
                self.assertEqual(s,test.start(i,epoch))
                if not old or i>=2:
                    self.assertEqual(s,old)
                else:
                    self.assertEqual(first(data.cases[i]['frames'],data.records[i][1],True,s),64)
        data.train = False
        with self.assertRaises(ValueError):
            Reach(data)
