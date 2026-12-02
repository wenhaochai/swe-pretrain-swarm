import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from preflight import check, sources


class ArchiveChecks(unittest.TestCase):
    def test_changes_rejected(self):
        entries=list(sources().items())
        name,original=entries[0]
        for case,members in [('same-length edit',[(name,bytes([original[0]^1])+original[1:])]+entries[1:]),
                             ('missing',entries[:-1]), ('duplicate',entries+[entries[0]]),
                             ('unexpected',entries+[('../extra.py',b'')])]:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'bad.tar.gz'
                with tarfile.open(path,'w:gz') as tar:
                    for key,body in members:
                        info=tarfile.TarInfo(key); info.size=len(body)
                        tar.addfile(info,io.BytesIO(body))
                with self.assertRaises(AssertionError): check(path)


if __name__=='__main__': unittest.main()
