"""Synthetic failure paths only; python -I test_diagnostic.py (no corpus inputs)."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest

scan = runpy.run_path(str(Path(__file__).with_name('diagnose.py')))['scan']


class Guard(unittest.TestCase):
    def test_inputs(self):
        s = dict(id='a', repo='alias', repo_key='canonical', instance_id='i', resolved=0, text='fake "repo_key":\n')
        t = dict(id='a', repo='alias', messages=[], resolved=0, instance_id='i', repo_key='canonical', split='train')
        def line(d): return json.dumps(d).encode() + b'\n'
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            root = Path(work)
            def read(view, raw, expected=1, baseline=None, compressed=False):
                (root/(view+'.jsonl.gz')).write_bytes(raw if compressed else gzip.compress(raw))
                return scan(root, view, expected, set(range(expected)), baseline)
            good = read('sessions', line(s))
            self.assertEqual(good, [('a', 0, 'canonical', 'i')]); read('traces', line(t), baseline=good)
            for bad in [line({**s, 'resolved':'0'}), line({**s, 'repo_key': {}}), b'{}\n',
                        line(s).replace(b'"id":', b'"id":"ambiguous","id":'),
                        line(s).replace(b'fake', b'\xff'), line(s).replace(b'fake',b'\\x'),
                        line(s)+line(s), line(s).rstrip(b'\n')]:
                with self.assertRaises((ValueError, KeyError)):
                    read('sessions', bad)
            with self.assertRaises(OSError): read('sessions',gzip.compress(line(s))[:-4],compressed=True)
            with self.assertRaises(ValueError): read('sessions',line(s)*2,2)
            with self.assertRaises(ValueError): read('sessions',line(s),2)
            for k, v in [('id','b'), ('instance_id','other'), ('repo_key','alias'), ('resolved',1)]:
                with self.assertRaises(ValueError): read('traces',line({**t,k:v}),baseline=good)
            two = read('sessions',line(s)+line({**s,'id':'b'}),2)
            with self.assertRaises(ValueError): read('traces',line({**t,'id':'b'})+line(t),2,two)


if __name__ == '__main__':
    unittest.main()
