from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_ar_t11 as study


class ReplayTests(unittest.TestCase):
    def test_t6_not_jr(self):
        packet = dict(JR=3.,JAlign=4.,paired_order=['JAlign','JR'],JAlign_JR=[1.])
        self.assertEqual(study.names(packet),dict(T6=3.,T11=4.,paired_order=['T11','T6'],T11_T6=[1.]))

    def test_paired_replay(self):
        data = SimpleNamespace(cases=[dict(patient='c',frames=16*(9839+3))])
        case = study.recipe.jm.opaque('c')
        reads = [dict(case=case,end=64+i*16,nframes=data.cases[0]['frames'],target=45.,JR=99.,T6=40.)
                 for i in range(9839)]
        frames = [dict(case=case,f=i,phase='ES',t=10,tp=6,p=7,model='T6') for i in range(2576)]
        pred = [dict(patient='c',view='ef',readings=[40.]*9839,target=45.)]
        pred += [dict(patient='c',view='seg',source_frame=i,phase='ES',target_pixels=10,predicted_pixels=7,
                      intersection=6,dice=12/17) for i in range(2576)]
        with patch.object(study.recipe.jm,'table',side_effect=lambda file:reads if file.name=='val_ef.csv' else frames), \
                patch.object(study,'csv_rows'):
            def check():
                return study.replay(Path('unused'),dict(JR=pred,JAlign=pred),data)
            self.assertTrue(check()['exact'])
            frames[0]['tp']=5
            with self.assertRaisesRegex(ValueError,'segmentation'):
                check()
            frames[0]['tp']=6
            reads[-1]['T6']+=1e-7
            with self.assertRaisesRegex(ValueError,'EF'):
                check()

    def test_no_early_test(self):
        for smoke in (True,False):
            with self.assertRaisesRegex(ValueError,'lock'):
                study.evaluate({},None,None,Path('unused'),'test',smoke)
