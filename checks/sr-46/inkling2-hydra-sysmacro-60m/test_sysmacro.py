import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'sr-46/inkling2-hydra-sysmacro-60m'))
import train as T
from train import M


BODY = '\n\n' + 'Use the synthetic café manual. ' * 7
HEADER, BOS, EOT = M.SYSTEM_HEADER, M.BOS_TEXT, M.EOT_TEXT
USER = HEADER.replace('system', 'user')


def fixture(rows):
    # A tiny source-token stream with explicit framework tokens and UTF-8 bytes.
    ranks = {bytes([b]): b for b in range(256)}
    specials = {s: 256 + i for i, s in enumerate(T.CANONICAL_SPECIALS)}
    base = M.CopyTikTok(M.COPY_BPE_PAT, ranks, specials, 280, specials[BOS], specials['<|end_of_text|>'])
    class Decoder:
        eot_id = specials[EOT]
        added_contents = tuple(specials)

        def decode_body(self, ids, lo, hi):
            hb = hi > lo and ids[lo] == base.bos_id
            he = hi > lo + int(hb) and ids[hi - 1] == base.eos_id
            return base.decode(ids[lo + int(hb):hi - int(he)]), hb, he

    stream, offsets = [], []
    for text in rows:
        lo = len(stream)
        stream.extend(base.encode(text))
        offsets.append((lo, len(stream)))
    return np.asarray(stream), np.asarray(offsets), Decoder()


def check_offsets(test, tok, text):
    ids = tok.encode(text)
    # Job 4 / judge convention: a group of fragments becomes decodable
    # together and shares one character span. Do not change this convention.
    expected = []
    pos, group_start = 0, 0
    for end in range(1, len(ids) + 1):
        group = b''.join(tok.pb[i] for i in ids[group_start:end])
        try:
            decoded = group.decode()
        except UnicodeDecodeError:
            continue
        expected.extend([(pos, pos + len(decoded))] * (end - group_start))
        pos += len(decoded)
        group_start = end
    test.assertEqual(tok.token_offsets(text), expected)
    test.assertEqual(b''.join(tok.pb[i] for i in ids), text.encode())
    test.assertEqual(tok.decode(ids), text)


class SysMacro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = ([BOS + HEADER + BODY + EOT + USER + str(i) + EOT for i in range(5)]
                + [HEADER + BODY + 'rare' + EOT] * 3
                + [USER + BODY + EOT, HEADER + BODY, HEADER + 'short' + EOT,
                   HEADER + BODY + '<think>' + EOT] * 5)
        cls.tok = T.fit_copy_tokenizer(*fixture(rows), 384, 64, 71)

    def test_selection_and_scope(self):
        tok = self.tok
        self.assertEqual(set(tok.system_bodies), {BODY})
        mid = tok.system_bodies[BODY]
        self.assertNotIn(mid, tok.special_tokens.values())
        self.assertLess(mid, tok.vocab_size)
        self.assertLessEqual(tok.vocab_size, 384)
        for text in (BODY, USER + BODY + EOT, 'quote' + HEADER + BODY + EOT,
                     HEADER + BODY, HEADER + BODY + '!' + EOT, BOS + BOS + HEADER + BODY + EOT):
            self.assertEqual(tok.encode(text), tok._enc.encode(text, allowed_special='all'))
        for prefix in ('', BOS):
            text = prefix + HEADER + BODY + EOT + HEADER + BODY + EOT
            ids = tok.encode(text)
            self.assertEqual(ids.count(mid), 1)
            self.assertEqual(ids, tok.encode(prefix + HEADER) + [mid] + tok.encode(EOT) + tok._enc.encode(HEADER + BODY + EOT, allowed_special='all'))
            tagger = T.ToolArgsTokenTagger(tok)
            self.assertEqual(tagger.tag_session_slice(np.array(ids), 0, len(ids))[ids.index(mid)], 1)

    def test_offsets_batch_reload(self):
        tok = self.tok
        texts = ['', '中😀é', BOS + HEADER + BODY + EOT + '🙂💬', USER + BODY + EOT]
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / 'tok.json')
            tok.save(path)
            restored = M.CopyTikTok.load(path)
            legacy_json = json.loads(Path(path).read_text()); del legacy_json['system_bodies']
            Path(path).write_text(json.dumps(legacy_json))
            legacy = M.CopyTikTok.load(path)
            self.assertEqual(legacy.encode(texts[2]), tok._enc.encode(texts[2], allowed_special='all'))
        for t in (tok, restored):
            self.assertEqual(t.encode_batch(texts), [tok.encode(s) for s in texts])
            self.assertEqual(t.encode_batch([]), [])
            for s in texts:
                check_offsets(self, t, s)

    def test_mixed_partial_utf8_offsets(self):
        ranks = {bytes([b]): b for b in range(256)}
        ranks.update({b'\xc3\xa9': 256, b'\xc3\xa9\xc3': 257})
        tok = M.CopyTikTok(r'.+', ranks, {'<bos>': 258, '<eos>': 259}, 260, 258, 259)
        self.assertEqual(tok.encode('éà'), [257, 160])
        self.assertEqual(tok.token_offsets('éà'), [(0, 2), (0, 2)])
        check_offsets(self, tok, 'éà')

    def test_window_causality(self):
        tok = self.tok
        prefix = tok.encode(BOS + HEADER + BODY + EOT)
        for suffix in ('ok', 'different🙂', HEADER + BODY + EOT):
            self.assertEqual(tok.encode(BOS + HEADER + BODY + EOT + suffix)[:len(prefix)], prefix)
        cfg = dict(vocab=tok.vocab_size, eos_id=tok.eos_id, layers=2, hidden=32, inter=64,
                   heads=2, kv_heads=1, head_dim=16, d_rel=8, rel_extent=32,
                   ngram_rows=31, ngram_dim=16, sliding_window_size=32)
        net = M.Inkling2Mini(cfg); net.init_weights(17)
        with torch.no_grad():
            net.memory.ngram_proj.weight.fill_(0.03)  # exercise nonzero memory
        model = M._M(net, tok, 'cpu', 64).eval()
        def logits(ids):
            return model.logits(torch.tensor([ids]))[0]
        a = logits(prefix + [12, 13]); b = logits(prefix + [tok.eos_id, 15])
        torch.testing.assert_close(a[:len(prefix)], b[:len(prefix)])
        # No session history or off-window macro state available to the next row.
        plain = [19, 21, 22, 23]
        joint = model.logits(torch.tensor([[prefix[-2], 1, 2, 3], plain]))
        torch.testing.assert_close(joint[1], logits(plain))


if __name__ == '__main__':
    unittest.main()
