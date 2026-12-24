import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from tools.verify_cr_bundle import verify


class Bundle(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / 'x.tgz'

    def make(self, key='JOD/metrics.csv', payload=b'report', tamper=False):
        content = json.dumps({key: hashlib.sha256(payload).hexdigest()}).encode()
        with tarfile.open(self.path, 'w:gz') as archive:
            for name, data in [('DONE.json', content), (key, b'x' if tamper else payload)]:
                meta = tarfile.TarInfo(name)
                meta.size = len(data)
                archive.addfile(meta, BytesIO(data))
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_safe_import_then_replay(self):
        signature = self.make()
        report = verify(self.path, signature, self.folder)
        self.assertEqual(report, verify(self.path, signature, self.folder))
        self.assertEqual((Path(report['path'])/'JOD/metrics.csv').read_bytes(), b'report')

    def test_invalid_results_never_written(self):
        for name in ['../abc.txt', 'test.json', 'A/params.pt', 'A/COn.csv', 'A\\run.json']:
            with self.assertRaises(ValueError):
                verify(self.path, self.make(name), self.folder)
        with self.assertRaises(ValueError):
            verify(self.path, self.make(tamper=True), self.folder)
        with self.assertRaises(ValueError):
            verify(self.path, 'b'*64, self.folder)
        self.assertFalse(list(self.folder.glob('verified_*')))
