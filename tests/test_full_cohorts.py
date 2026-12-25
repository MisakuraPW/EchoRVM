import unittest
from unittest.mock import patch

import numpy as np

from tools import full_cohorts as data


class FullCohortsTest(unittest.TestCase):
    def test_split_reordering_and_duplicate_binding(self):
        groups = list(map(str,range(100)))
        a = data.split_keys(groups)
        self.assertEqual(a,data.split_keys(groups[::-1]+groups[20:60]))
        self.assertEqual([list(a.values()).count(s) for s in data.SPLITS],[80,10,10])

    def test_offset_mask_geometry(self):
        x = np.zeros((80,112),np.uint8)
        x[0,0] = 3
        y = data.resize(x,data.fit_shape(x),True)
        self.assertEqual(y.shape,(112,112))
        self.assertEqual(y[16,0],3)
        self.assertEqual(y.sum(),3)

    def test_private_missing_is_not_zero(self):
        rows = [dict(key='view1'),dict(key='view2')]
        cycles = [dict(key=str(i),views=dict(a=dict(cine='view1'),b=dict(cine='view2')),
                       source_row0=i,has_consistent_ef=i==1) for i in range(2)]
        with patch.object(data,'lines',side_effect=[[],cycles]),patch.object(
                data.np,'load',side_effect=[None,np.array([0.,53.])]):
            data.labels('GEMS_LV',rows)
        for row in rows:
            self.assertEqual(row['ef'],[('1',53.)])
