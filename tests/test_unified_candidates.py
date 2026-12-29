import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from tools import unified_candidates as q


class ManualCandidates(unittest.TestCase):
    def test_cli_reaches_input_checks(self):
        import runpy
        import sys
        from tools import unified_cr as cr

        for name, guard, expected in [('G-Contrast', 'private_cache', q.PRIVATE),
                                      ('MI-LPFT', 'source', q.V1)]:
            for mode in ('smoke', 'run'):
                argv = q.command(name, mode)[1][2:]
                with patch.object(sys, 'argv', argv), patch.object(cr, guard, side_effect=StopIteration) as check:
                    with self.assertRaises(StopIteration):
                        runpy.run_path(argv[0], run_name='__main__')
                    check.assert_called_once_with(expected)

    def test_exact_order(self):
        self.assertEqual(list(q.SNAPS),['C-Equal','G-Contrast','MI-LPFT'])
        for name, code, entry in zip(q.SNAPS,['9ce7be1','80a10cb','2f4845d'],
                                    ['cardiac_deploy','gems_contrast','mi_lpft']):
            for mode in ['smoke','run']:
                cwd, args = q.command(name,mode)
                self.assertTrue(cwd.name.endswith(code))
                self.assertEqual(args[2],'tools/'+entry+'.py')
                self.assertEqual(args[-1],mode)
                self.assertEqual(str(q.PRIVATE) in args,name=='G-Contrast')

    def test_no_wait(self):
        with TemporaryDirectory() as tmp, patch.object(q,'V1',Path(tmp)):
            with self.assertRaises(RuntimeError):
                q.baseline()
            q.bind(Path(tmp)/'COMPLETE.json',dict(ssl='incomplete'))
            with self.assertRaises(AssertionError):
                q.baseline()
        for answer in [['123'],['','2048']]:
            with patch.object(q.subprocess,'check_output',side_effect=answer):
                with self.assertRaises(RuntimeError):
                    q.idle()

    def test_seal_and_recheck(self):
        with TemporaryDirectory() as tmp, patch.object(q,'DEST',Path(tmp)), patch.object(q,'verify'):
            root = Path(tmp)/'formal'
            root.mkdir()
            q.bind(root/'val.json',dict(n=47))
            h = q.seal('demo',root,{})
            self.assertEqual(q.seal('demo',root,{}),h)
            q.bind(root/'cases.json',{})
            with self.assertRaises(AssertionError):
                q.seal('demo',root,{})
