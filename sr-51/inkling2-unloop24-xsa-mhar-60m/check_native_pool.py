"""Tiny synthetic CPU-only native-pool checks; no mounted data or training."""
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import numpy as np
import torch
with patch.object(torch.cuda, 'is_available', return_value=False):
    import train as T
import native_extra as E


def turn(role, body):
    return f'<|start_header_id|>{role}<|end_header_id|>\n{body}<|eot_id|>'


def row(label, *, repo='fit/name', tool='edit', role='assistant', **kw):
    return dict(repo=repo, resolved=True, text=E._BOS + turn('system', 'instructions ' * 12) +
                turn('user', label) + turn(role, '<think>plan</think><tool_call>{"name":"' + tool +
                                           '","arguments":{"x":"café"}}</tool_call>'), **kw)


class PoolCheck(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.train = Path(tmp.name) / 'train'
        self.write(None, row('primary'), row('held', repo='Case.git.git', tool='hidden'))
        specials = {s: 256 + i for i, s in enumerate(T.CANONICAL_SPECIALS)}
        self.tok = T.M.CopyTikTok(T.M.ISO_HOMO_COPY_BPE_PAT, {bytes([i]): i for i in range(256)},
                                  specials, 256 + len(specials), specials[E._BOS], specials['<|end_of_text|>'])
        self.tagger = T.ToolArgsTokenTagger(self.tok)

    def write(self, source, *rows):
        path = (self.train / 'extra' / source if source else self.train) / E._FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, 'wb') as f:
            for r in rows:
                f.write((r if isinstance(r, bytes) else json.dumps(r).encode()) + b'\n')

    def pool(self):
        return E.build_pool(self.train, self.tok, self.tagger, {'case.git'})

    def test_actual_holdout_both_passes_and_round_robin(self):
        # Holdout key is already canonical: repo_key('case.git') != 'case.git'.
        b = row('B')
        self.write('b', b, row('B2'))
        self.write('a', row('held', repo='Case.git.git'), row('ambiguous', repo_key='bad/x'),
                   row('unknown', repo=None), row('dev', split='dev'), row('failed') | {'resolved': 0},
                   row('A'), b, row('A2'))
        self.write('mismatch', row('wrong-tool', tool='hidden'))
        self.write('no-role', row('pretend', role='user'))
        with patch.object(E, 'POOL_SESSIONS', 3):
            p = self.pool()
            self.assertEqual([(s.source.split('/')[1], s.line) for s in p], [('a', 6), ('b', 1), ('a', 8)])
            self.assertEqual(E.pool_digest(p), E.pool_digest(self.pool()))
        self.assertEqual(p[0].sha256, hashlib.sha256(row('A')['text'].encode()).hexdigest())
        self.assertTrue(all(s.repo == 'fit_name' for s in p))
        s = p[0]
        self.assertEqual(b''.join(self.tok.pb[i] for i in s.ids[:-1]), row('A')['text'].encode())
        self.assertEqual((s.ids.dtype, s.cats.dtype, s.ids[-1], s.cats[-1]),
                         (np.uint16, np.uint8, self.tok.eos_id, 0))
        self.assertTrue(np.any(s.cats == 5) and np.any((s.cats == 6) | (s.cats == 7)))
        digest = E.pool_digest(p)
        self.assertNotEqual(digest, E.pool_digest(p[::-1]))
        for k, v in dict(ids=s.ids[::-1].copy(), cats=s.cats[::-1].copy(), repo='x', source='y',
                         line=3, sha256='0'*64).items():
            self.assertNotEqual(digest, E.pool_digest((replace(s, **{k: v}), *p[1:])))

    def test_physical_line_and_byte_boundaries(self):
        self.write('a', b'X' * 5000, row('A'))
        with patch.object(E, 'LINE_BYTES', 1024):
            self.assertEqual(self.pool()[0].line, 2)
            for k, v in dict(PREFIX_BYTES=4500, PROFILE_LINES=1, EMIT_LINES=1).items():
                with patch.object(E, k, v):
                    self.assertEqual(self.pool(), ())
        self.write('a', row('A' * 2000), row('B'))
        with patch.object(E, 'TEXT_BYTES', 1000), patch.object(self.tok, 'encode', wraps=self.tok.encode) as enc:
            self.assertEqual(self.pool()[0].line, 2)
            enc.assert_called_once_with(row('B')['text'])

    def test_source_encode_and_retention_budgets(self):
        self.write('b', row('B'))
        self.write('a', row('A'), row('A2'), row('A3'))
        first = self.pool()[0]
        n = len(first.ids)
        size = len(row('A')['text'].encode())
        with patch.object(E, 'ENCODES_PER_SOURCE', 1):
            self.assertEqual(len(self.pool()), 2)
        with patch.object(E, 'MAX_SOURCES', 1):
            self.assertEqual({s.source for s in self.pool()}, {first.source})
        with patch.object(E, 'MAX_ENTRIES', 1), self.assertRaisesRegex(ValueError, 'enumeration'):
            self.pool()
        with patch.object(E, 'ENCODE_BYTES_PER_SOURCE', size-1), patch.object(self.tok, 'encode') as enc:
            self.assertEqual(self.pool(), ())
            enc.assert_not_called()
        with patch.object(E, 'SESSION_TOKENS', n-1), patch.object(self.tagger, 'tag_session_slice') as tag:
            self.assertEqual(self.pool(), ())
            tag.assert_not_called()
        for k, v in dict(POOL_BYTES=first.ids.nbytes + first.cats.nbytes + len(E._provenance(first)),
                         POOL_TEXT_BYTES=size, POOL_TOKENS=n).items():
            with patch.object(E, k, v):
                self.assertEqual(len(self.pool()), 1)
            with patch.object(E, k, v-1):
                self.assertEqual(self.pool(), ())

    def test_refusals(self):
        self.write('a', row('A'))
        for bad in (None, 'case.git', [], {''}, {'Acme/Raw'}):
            with self.assertRaises(ValueError):
                E.build_pool(self.train, self.tok, self.tagger, bad)
        self.tok.pb[ord('A')] = b'x'
        with self.assertRaisesRegex(ValueError, 'roundtrip'):
            self.pool()
        (self.train / 'extra' / 'alias').symlink_to(self.train)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.pool()


class MixerCheck(unittest.TestCase):
    def test_global_cursor_and_boundaries(self):
        # Donor replay contract: shard one global batch without changing any draw.
        bos, eos, width, batch = 31, 32, 8, 32
        pool = tuple(E.ExtraSession('synthetic', v, 'repo', str(v),
                     np.array([bos] + [v]*n + [eos], np.uint16),
                     np.array([0] + [6]*n + [0], np.uint8)) for v, n in ((1, 7), (2, 14)))
        def row(opening):
            ids = np.full(width, 12, np.int64)
            if opening:
                ids[0] = bos
            return ids, np.full(width, 5, np.uint8), np.arange(width) >= (0 if opening else 2)

        def render(mixer, lane, pos):
            old = row(lane % 2 == 0)
            new, rec, candidate = mixer.replace(old, epoch=2, step=pos, lane=lane, batch=batch)
            if rec is None:
                self.assertIs(new, old)
            else:
                self.assertTrue(candidate)
                _, line, at = rec
                self.assertEqual(at == 0, old[0][0] == bos)
                s = pool[line-1]
                np.testing.assert_array_equal(new[0], s.ids[at:at+width])
                np.testing.assert_array_equal(new[1], np.where(old[2], s.cats[at:at+width], 0))
                targets = lambda r: T.build_dense_targets(*(x[None, :] for x in r), eos)[2]
                np.testing.assert_array_equal(targets(new), targets(old))
            return rec

        reference = T.WindowMixer(pool, eos, bos, 51)
        ranks = [T.WindowMixer(pool, eos, bos, 51) for _ in range(8)]
        for pos in range(6):
            expected = [render(reference, lane, pos) for lane in range(batch)]
            self.assertEqual(sum(v is not None for v in expected), batch // 8)
            for rank in reversed(range(8)):
                for lane in range(4*rank, 4*rank+4):
                    self.assertEqual(render(ranks[rank], lane, pos), expected[lane])

        always = T.WindowMixer(pool, eos, bos, 51, every=1)
        for kind in ('packed', 'padding', 'eos', 'mask_hole'):
            old = row(False)
            if kind == 'packed': old[0][4] = bos
            if kind == 'padding': old[2][-1] = False
            if kind == 'eos': old[0][-1] = eos
            if kind == 'mask_hole': old[2][4] = False
            new, rec, candidate = always.replace(old, epoch=0, step=0, lane=0, batch=1)
            self.assertTrue(candidate)
            self.assertIsNone(rec)
            self.assertIs(new, old)


if __name__ == '__main__':
    unittest.main(verbosity=2)
