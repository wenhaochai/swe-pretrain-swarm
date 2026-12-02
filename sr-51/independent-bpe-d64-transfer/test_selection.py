"""Synthetic-only selection and streaming tests. Run with python -IB test_selection.py."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as s


class PanelTests(unittest.TestCase):
    def test_global_singletons_exact_keyed_order_and_exclusions(self):
        keys = ['dup', 'fit', 'dup', 'legacy', 'prior', 'á', 'b', 'c', 'd', 'e']
        doc = s.select(keys, [1], [3], [4], 3)
        digest = lambda k: hashlib.blake2b(k.encode(), key=b'sr51-independent-bpe-d64-transfer-v1', digest_size=32).hexdigest()
        expected = sorted(keys[5:], key=digest)[:3]
        self.assertEqual(doc['repo_keys'], expected)
        self.assertEqual(doc['ids'], list(map(keys.index, expected)))
        self.assertEqual(doc['rank_hex'], list(map(digest, expected)))
        self.assertEqual(doc['eligible_singletons'], 5)
        # Traversal / row index order must not affect repository membership.
        rev = list(reversed(keys))
        self.assertEqual(s.select(rev, [8], [6], [5], 3)['repo_keys'], expected)

    def test_fail_closed(self):
        for ids in ([True], [0, 0], [2], [-1]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                s.select(['a', 'b'], ids, [], [], 1)
        for keys in (['a', 'a'], [' ', 'b'], ['a', None]):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                s.select(keys, [], [], [], 1)
        with self.assertRaises(ValueError):
            s.select(['a', 'b'], [1], [], [], 2)

    def test_only_read_real_top_level_key(self):
        fake = {'id':'embedded "repo_key": "WRONG"', 'repo_key':'a"/é', 'text':'ignored'*50000}
        raw = json.dumps(fake).encode()
        with patch.object(s.json, 'loads', wraps=json.loads) as loads:
            self.assertEqual(s._repo_key(raw), fake['repo_key'])
            self.assertLess(max(len(call.args[0]) for call in loads.call_args_list), 32)
        # Changed layout (including nested key, escaped field name and long
        # text in front) must never match a key inside another field.
        layouts = [b'{"extra":{"repo_key":"WRONG"},"repo_key":"right"}',
                   b'{"r\\u0065po_key":"right"}',
                   json.dumps({'text': 'A'*9000, 'repo_key':'right'}).encode()]
        for line in layouts:
            self.assertEqual(s._repo_key(line), 'right')
        for line in (b'{"repo":"unknown"}', b'{"repo_key":null}', b'{"repo_key":3}'):
            with self.assertRaises(ValueError):
                s._repo_key(line)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [dict(id=f'd{i}', instance_id=f't{i}', repo_key=f'r{i}', text=f'x{i}') for i in range(4)]

    def write(self, name, rows):
        with gzip.open(self.root / (name + '.jsonl.gz'), 'wb') as f:
            for row in rows:
                f.write((row if isinstance(row, bytes) else json.dumps(row).encode()) + b'\n')

    def test_only_selected_rows_parsed_and_aligned_in_order(self):
        rows = [b'not parsed', self.rows[1], b'not parsed', self.rows[3]]
        self.write('sessions', rows)
        self.write('traces', rows)
        self.assertEqual(list(s.load_aligned((i for i in [3, 1]), self.root)),
                         [(i, self.rows[i], self.rows[i]) for i in [1, 3]])
        self.assertEqual(list(s.load_sessions([], self.root)), [])

    def test_held_texts_not_selected_by_content(self):
        self.write('sessions', self.rows)
        with patch.object(s.json, 'loads', wraps=json.loads) as loads:
            keys,texts = s._scan({3,0}, self.root)
            full_rows = [c.args[0] for c in loads.call_args_list if c.args[0].startswith(b'{')]
            self.assertEqual(len(full_rows), 2)
        self.assertEqual(keys, [r['repo_key'] for r in self.rows]); self.assertEqual(texts, {0:'x0',3:'x3'})

    def test_shift_or_missing_identity_or_truncation_rejected(self):
        self.write('sessions', self.rows)
        for tr in (self.rows[1:], self.rows[:1], [dict(self.rows[0]), dict(self.rows[1], id=None)],
                   [self.rows[0], dict(self.rows[1], instance_id='other')],
                   [self.rows[0], dict(self.rows[1], repo_key='other')],
                   [self.rows[0], dict(self.rows[1], split='dev')]):
            self.write('traces', tr)
            with self.assertRaises(ValueError):
                list(s.load_aligned([1], self.root))
        with self.assertRaises(ValueError):
            list(s.load_sessions([4], self.root))
        with self.assertRaises(ValueError):
            list(s.load_aligned([0,0], self.root))


if __name__ == '__main__':
    unittest.main()
