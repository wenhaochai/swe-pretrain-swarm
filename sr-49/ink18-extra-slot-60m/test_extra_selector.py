"""Focused selector tests (no persisted corpus, CUDA, checkpoints or fitting).

Run: python -IB /path/to/test_extra_selector.py
"""
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import extra_slot as e


class ByteTokenizer:
    def __init__(self):
        symbols = [e.BOS, e.EOS, e.SH, e.EH, e.EOT]
        special = {s: 256+i for i, s in enumerate(symbols)}
        self.pb = [bytes([i]) for i in range(256)] + [s.encode() for s in symbols]
        self._enc = tiktoken.Encoding(name='fixture', pat_str='(?s).',
                                      mergeable_ranks={bytes([i]): i for i in range(256)}, special_tokens=special)
        self.bos_id, self.eos_id, self.vocab_size = 256, 257, len(self.pb)

    def _split_system(self, text):
        return [], text

    def fit(self, *a, **kw):
        raise AssertionError('must not fit on extra')


class Tagger:
    enabled, sh_id, eh_id = True, 258, 259
    asst_ids = list(b'assistant')

    @staticmethod
    def _match_role(head, p, role, eh_id):
        return list(head[p+1:p+2+len(role)]) == role+[eh_id]

    def tag_session_slice(self, ids, start, end):
        return np.full(end-start, 6, dtype=np.uint8)


def chat(user, body, system='system-fixture'):
    return (e.BOS + e.SH + 'system' + e.EH + system + e.EOT
            + e.USER + user + e.EOT + e.ASST + body + e.EOT)


def row(key, prompt, body, sid, **kw):
    return dict(repo_key=key, id=sid, text=chat(prompt, body), resolved=1, **kw)


def write(path, rows):
    with gzip.open(path, 'wb') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False).encode() + b'\n')


class Selector(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.train = root/'train'
        self.dest = root/'tmp'; self.dest.mkdir()
        self.extra = self.train/'extra/a/sessions.jsonl.gz'
        self.extra.parent.mkdir(parents=True)
        self.native = [row('owner_held.repo', 'native task α', 'native-only-body'*4, 'nh', repo='https://github.com/OWNER/held.repo.git'),
                       row('owner_seen', 'seen training task', 'seen-only-body'*3, 'ns')]
        self.tok, self.tag = ByteTokenizer(), Tagger()

    def prepare(self, rows, held=(0,), src=(0,), toks=None):
        write(self.train/'sessions.jsonl.gz', self.native)
        if not self.extra.is_symlink():
            write(self.extra, rows)
        native_ids = [e._pack(r['text'], self.tok) for r in self.native]
        lens = np.cumsum([0] + [len(ids) for ids in native_ids])
        scanner = e.StrictNativeScanner(self.train, len(self.native))
        try:
            return e.prepare(self.train, self.dest, self.tok, self.tag,
                             np.concatenate(native_ids) if toks is None else toks,
                             np.array([lens[:-1],lens[1:]]).T, ([],[r['repo_key'] for r in self.native],[]),
                             held, held_source_indices=src, strict_scanner=scanner, crop_lengths=(24,36))
        finally:
            scanner.close()

    def test_exact_crops_quota_and_unknowns(self):
        rows = [row('owner/held-repo', 'wrong repo aliases', 'body', 'x0'),
                row('other_new', 'native task α', 'new answer', 'x1'),
                row('other_new', 'seen training task', 'different answer', 'x2'),
                row('other_new', 'ok task', 'first answer'*8, 'x3'),
                row('other_new', 'ok task', 'new fake response', 'x4'),
                row('other_new', 'other task', 'second answer'*8, 'x5'),
                row('other_new', 'third task', 'quota', 'x6'),
                row('other_bad', 'another task', 'conflicting aliases', 'x7', repo='another/different'),
                dict(row('other_bad', 'another task', 'ambiguous resolution', 'x8'), resolved='1'),
                dict(row('other_bad', 'another task', 'no closure', 'x9'), text=e.USER+'x'+e.ASST+'a'),
                dict(row('other_bad', 'another task', 'duplicate BOS', 'xa'), text=e.BOS + chat('bad', 'x'))]
        # Matching user body should be excluded even if first system differs.
        rows[1]['text'] = chat('native task α', 'different answer', system='different harness')
        audit = self.prepare(rows)
        self.assertEqual(audit['prepared_docs'], 2)
        self.assertEqual(audit['prepared_repos'], 1)
        self.assertEqual(audit['scanned_rows'], len(rows))
        self.assertEqual(audit['rejected']['native_repo'], 1)
        self.assertEqual(audit['rejected']['repo_quota'], 1)
        self.assertGreater(audit['rejected_crops']['held'], 0)
        self.assertGreater(audit['rejected_crops']['extra'], 0)
        toks, cats, off = e.open_pool(self.dest)
        allow = e.open_allowed_crops(self.dest)
        held = e._pack(self.native[0]['text'], self.tok)
        deny = {tuple(held[a:b]) for a,b in e._spans(len(held), (24,36), end_aligned=True)}
        seen = set()
        expected = set()
        for idx,(lo,hi) in enumerate(off):
            ids = toks[lo:hi]
            self.assertEqual(ids[0], self.tok.bos_id); self.assertEqual(ids[-1], self.tok.eos_id)
            self.assertEqual(len(ids), len(cats[lo:hi]))
            for a,b in sorted(set(e._spans(len(ids), (24,36)))):
                raw = tuple(ids[a:b])
                if raw not in deny and raw not in seen:
                    seen.add(raw); expected.add((lo+a,lo+b))
            # Prefix is identical to held, but unique later windows from this
            # session *are* usable. Verify membership for EVERY candidate range.
            self.assertNotIn((lo,lo+24), allow)
            self.assertTrue(any(lo<a<b<=hi for a,b in allow))
        self.assertSetEqual(expected, allow)
        self.assertTrue(any(b-a < 24 for a,b in allow), 'a truncated tail must survive')
        self.assertEqual(len(allow), audit['prepared_crops'])

    def test_conflicting_native_aliases_close_gate(self):
        self.native[0]['repo'] = 'other/repo'
        with self.assertRaisesRegex(e.ExtraUnavailable, 'unknown_holdout_identity'):
            self.prepare([])
        self.assertFalse((self.dest/e._POOL).exists())

    def test_incomplete_held_identity_and_no_partial_outputs(self):
        self.native[0]['text'] = e.BOS + e.USER + 'truncated'
        with self.assertRaisesRegex(e.ExtraUnavailable, 'unknown_holdout_identity'):
            self.prepare([])
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_empty_and_wrong_mapping(self):
        with self.assertRaisesRegex(e.ExtraUnavailable, 'no_eligible_data'):
            self.prepare([])
        with self.assertRaisesRegex(e.ExtraUnavailable, 'unknown_holdout_identity'):
            self.prepare([], src=(1,))
        with self.assertRaisesRegex(e.ExtraUnavailable, 'unknown_holdout_identity'):
            self.prepare([], held=(), src=())
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_redirect_rejected(self):
        other = self.dest/'other.gz'; write(other,[])
        self.extra.symlink_to(other)
        with self.assertRaisesRegex(e.ExtraUnavailable, 'input_path_redirected'):
            self.prepare([])

    def test_missing_subset_does_not_launch_native_scanner(self):
        from unittest.mock import patch
        write(self.train/'sessions.jsonl.gz', self.native)
        with patch.object(e.subprocess, 'Popen', side_effect=AssertionError('unexpected scanner launch')) as spawn:
            for root in (self.train, self.train.parent):
                with self.assertRaisesRegex(e.ExtraUnavailable, 'missing_extra_a'):
                    e.StrictNativeScanner(root, len(self.native))
            spawn.assert_not_called()

    def test_limited_lines_and_no_fabricated_aliases(self):
        import io
        self.assertEqual(list(e._lines(io.BytesIO(b'a'*5000+b'\nx\n'), 16)), [None, b'x\n'])
        for value in ('', 'none/project', 'https://example.com/foo/bar', 'owner/..', 'abc/xy/z', 'ówner/repo'):
            self.assertIsNone(e._canon(value))
        for obj in ({'repo':'owner/project', 'repo_key':None}, {'repo':'owner/project', 'repo_key':'another_project'}):
            self.assertIsNone(e._repo(obj))
        self.assertEqual(e._row(b'{"repo":"a/b","repo":"a/c"}'), {})


if __name__ == '__main__':
    unittest.main()
