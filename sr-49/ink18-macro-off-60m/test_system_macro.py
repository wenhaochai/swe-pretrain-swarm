"""Fit on synthetic train rows only; no corpus or checkpoints required.

Run: python -I -B test_system_macro.py
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train
from model import CopyTikTok, SYSTEM_HEADER, build_transducer_conjugate_tables

BOS, EOT = '<|begin_of_text|>', '<|eot_id|>'


def message(body, tail=''):
    return SYSTEM_HEADER + body + EOT + tail


class MacroFixture(unittest.TestCase):
    def test_train_fit_frozen_encode_and_reload(self):
        # Synthetic Unicode body at threshold, below-threshold body, embedded role marker.
        known = ' sample π中🙂\n' * 20
        rare = ' separate body ' * 20
        nested = known + '<|start_header_id|>user'
        rows = [BOS + message(body, str(i)) for i, body in enumerate(
            [known] * 4 + [rare] * 3 + [nested] * 4)]
        src = '/data/tokenizer/tokenizer.json'  # fixed source codec only
        codec = Tokenizer.from_file(src)
        decoder = train.SourceDecoder(src)
        arr = [codec.encode(row, add_special_tokens=False).ids for row in rows]
        edges = np.cumsum([0] + list(map(len, arr)))
        inputs = (np.concatenate(arr).astype(np.uint32), np.column_stack((edges[:-1], edges[1:])), decoder)
        fit = lambda enabled: train.fit_copy_tokenizer(*inputs, 512, len(rows), 9, system_macro=enabled)
        tok = fit(True)
        self.assertEqual(set(tok.system_bodies), {known})
        off = fit(False)
        self.assertFalse(off.system_bodies)
        self.assertLessEqual(tok.vocab_size, 512)
        mid = tok.system_bodies[known]
        self.assertNotIn(mid, tok.special_tokens.values())
        self.assertEqual(tok.decode([mid]), known)
        self.assertEqual(build_transducer_conjugate_tables(tok, tok.vocab_size)[2][mid], mid)
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / 'custom_tok.json')
            tok.save(f)
            loaded = CopyTikTok.load(f)
            unseen = known + 'different'
            negatives = [message(rare), message(nested), message(unseen) * 4,
                         SYSTEM_HEADER + known, 'quoted: ' + message(known),
                         message(known).replace('system', 'assistant', 1)]
            for t in (tok, loaded):
                for text in negatives * 4:  # repeated unseen inputs never become macros
                    self.assertEqual(t.encode(text), t._enc.encode(text, allowed_special='all'))
                for prefix in ('', BOS):
                    text = prefix + message(known, ' tail')
                    ids, offsets = t.encode(text), t.token_offsets(text)
                    self.assertEqual(ids.count(mid), 1)
                    self.assertEqual(t.decode(ids), text)
                    self.assertEqual(len(ids), len(offsets))
                    start = len(prefix + SYSTEM_HEADER)
                    self.assertEqual(offsets[ids.index(mid)], (start, start + len(known)))
                    self.assertEqual(offsets[-1][1], len(text))
                    self.assertEqual(t.encode_batch([text] + negatives), list(map(t.encode, [text] + negatives)))
                    # Once the message closes, suffixes cannot affect its token IDs.
                    closed = t.encode(prefix + message(known))
                    self.assertEqual(t.encode(text)[:len(closed)], closed)
                    self.assertEqual(t.encode(text + message(known)).count(mid), 1)
                self.assertEqual(set(t.system_bodies), {known})
            # Old checkpoints without the optional map remain ordinary BPE.
            off.save(f)
            old = json.loads(Path(f).read_text())
            del old['system_bodies']
            Path(f).write_text(json.dumps(old))
            self.assertEqual(CopyTikTok.load(f).encode(rows[0]), off.encode(rows[0]))


if __name__ == '__main__':
    unittest.main()
