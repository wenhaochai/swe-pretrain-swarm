"""Tiny synthetic CPU-only check; uses the pinned control's tokenizer and tagger."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'inkling2-unloop24-xsa-mhar-60m' / 'recipe')]
import native_extra as E
import train as T

BOS, EOS, SH, EH, EOT = ('<|begin_of_text|>', '<|end_of_text|>', '<|start_header_id|>',
                         '<|end_header_id|>', '<|eot_id|>')
BODY = 'Example synthetic task instructions. ' * 5


def turn(role, text):
    return SH + role + EH + '\n' + text + EOT


def text(tool='fixture_edit', body=BODY, role='assistant'):
    return (BOS + turn('system', body) + turn('user', 'find café') + turn(role,
            '<think>check</think>\n<tool_call>{"name":"' + tool + '","arguments":{"x":"é"}}</tool_call>'))


def row(key, **kw):
    return {'repo_key': key, 'text': text(), 'resolved': 1, **kw}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for obj in rows:
            print(json.dumps(obj), file=f)


class PilotCheck(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'train'
        self.file = 'sessions.jsonl.gz'
        self.extra = self.root / 'extra'
        self.src = self.extra / 'runtime-new-name' / self.file
        write(self.root / self.file, [row('base/one'), row('Acme/Excluded', text=text('heldonly'))])
        write(self.src, [row('acme__excluded__2.0'), row(None), row('keep/x', repo='other/name'),
                         row('skip/fail', resolved=0), row('skip/wrong', split='dev'),
                         row('keep/ok', repo='KEEP__OK.git'), row('skip/wrongrole', text=text(role='user'))])
        specials = {s: 256+i for i,s in enumerate((BOS, EOS, SH, EH, EOT, '<think>', '</think>'))}
        self.tok = T.M.CopyTikTok(T.M.ISO_HOMO_COPY_BPE_PAT, {bytes([i]): i for i in range(256)},
                                  specials, 256+len(specials), specials[BOS], specials[EOS])
        self.tagger = T.ToolArgsTokenTagger(self.tok)

    def sessions(self, held=('Acme/Excluded',)):
        return list(E._sessions(self.root, self.tok, self.tagger, held))

    def test_discovery_provenance_and_roles(self):
        # The excluded primary's vocabulary must not influence discovery.
        write(self.extra / 'unseen-schema' / self.file, [row('keep/other', text=text('heldonly'))])
        write(self.extra / 'different-system' / self.file, [row('keep/other', text=text(body='wrong'))])
        (s,) = self.sessions()
        raw = text().encode()
        self.assertEqual((s.source, s.line, s.repo, s.sha256), ('extra/runtime-new-name/' + self.file,
                         6, 'keep_ok', hashlib.sha256(raw).hexdigest()))
        self.assertEqual(s.ids.dtype, T.np.uint16)
        self.assertEqual(s.ids[-1], self.tok.eos_id)
        self.assertEqual(b''.join(self.tok.pb[i] for i in s.ids[:-1]), raw)
        # Independent byte anchors: multibyte user bytes, think, tool wrapper and argument.
        offsets = T.np.cumsum([0] + [len(self.tok.pb[i]) for i in s.ids])
        for anchor, roles in [(b'Example', {1}), ('café'.encode(), {2}), (b'check', {3,8}),
                              (b'fixture_edit', {5}), ('é"}'.encode(), {6,7})]:
            at = raw.index(anchor)
            self.assertIn(int(s.cats[offsets.searchsorted(at, side='right')-1]), roles)
        self.assertEqual(s.cats[-1], 0)

    def test_off_and_unknown_holdout(self):
        with patch.object(E, '_sessions', side_effect=AssertionError('OFF touched discovery')):
            self.assertEqual(list(E.train_extra_sessions(None, None)), [])
        for bad in (None, [], [''], [None], 'repo'):
            with self.assertRaises(ValueError):
                self.sessions(bad)

    def test_symlink_rejected(self):
        (self.extra / 'escaped').symlink_to(self.root.parent)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.sessions()

    def test_corrupt_tokenizer_rejected(self):
        self.tok.pb[ord('x')] = b'?'
        with self.assertRaisesRegex(ValueError, 'byte roundtrip'):
            self.sessions()


if __name__ == '__main__':
    unittest.main(verbosity=2)
