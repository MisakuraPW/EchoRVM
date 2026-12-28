import io
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from tools.gems_extension import join_volumes, rows


class Supplement(unittest.TestCase):
    def test_member_crossing_boundary(self):
        z = io.BytesIO()
        with zipfile.ZipFile(z, 'w') as f:
            f.writestr('one', b'a'*120)
            f.writestr('two', b'b'*160)
            second = f.getinfo('two').header_offset
        buf = bytearray(z.getvalue())
        cut = 81
        directory, = struct.unpack_from('<I',buf,len(buf)-6)
        pos = buf.index(b'PK\x01\x02',directory+1)
        struct.pack_into('<H',buf,pos+34,1)
        struct.pack_into('<I',buf,pos+42,second-cut)
        struct.pack_into('<HH',buf,len(buf)-18,1,1)
        struct.pack_into('<I',buf,len(buf)-6,directory-cut)
        with tempfile.TemporaryDirectory() as folder:
            a,b,c = [Path(folder)/k for k in ('a','b','c')]
            a.write_bytes(buf[:cut])
            b.write_bytes(buf[cut:])
            join_volumes(a,b,c)
            with zipfile.ZipFile(c) as f:
                self.assertIsNone(f.testzip())
                self.assertEqual(f.read('two'), b'b'*160)
            with self.assertRaises(FileExistsError):
                join_volumes(a,b,c)

    def test_duplicate_key(self):
        with zipfile.ZipFile(io.BytesIO(),'w') as z:
            z.writestr('label','sample,view\n1,A\n1,A\n')
            with self.assertRaisesRegex(ValueError,'ambiguous identity'):
                rows(z,'label',('sample','view'))
