"""Measure token counts, not model quality, with transient full-size BPE fits.

The two fits use the same pool, excluding every evaluation session. The third
encoding bypasses only macro substitution with the macro-on merge ranks fixed.
No tokenizer, session text, or token arrays are saved.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train


def main():
    tokens, offsets = train.load_source_tokens('/data/train')
    decoder = train.SourceDecoder('/data/tokenizer/tokenizer.json')
    rng = np.random.default_rng(4906)
    held = np.sort(rng.choice(len(offsets), size=128, replace=False))
    fit_offsets = np.delete(offsets, held, axis=0)
    fit = dict(target_vocab=32768, fit_docs=2800, seed=0)
    on, off = [train.fit_copy_tokenizer(tokens, fit_offsets, decoder, **fit, system_macro=enabled)
               for enabled in (True, False)]
    n_on = n_off = n_bypass = hits = n_bytes = 0
    for i in held:
        lo, hi = map(int, offsets[i])
        text, bos, eos = decoder.decode_body(tokens, lo, hi)
        text = ('<|begin_of_text|>' if bos else '') + text + ('<|end_of_text|>' if eos else '')
        a, b = on.encode(text), off.encode(text)
        bypass = on._enc.encode(text, allowed_special='all')
        if any(t.decode(ids) != text for t, ids in ((on, a), (off, b), (on, bypass))):
            raise ValueError('tokenizer roundtrip failed')
        hits += bool(on._split_system(text)[0])
        n_on += len(a)
        n_off += len(b)
        n_bypass += len(bypass)
        n_bytes += len(text.encode('utf-8'))
    print(json.dumps(dict(sessions=len(held), bytes=n_bytes, hits=hits, bodies=len(on.system_bodies),
                          vocab_on=on.vocab_size, vocab_off=off.vocab_size, macro_on=n_on,
                          macro_off=n_off, macro_bypass=n_bypass, saved_vs_off=n_off - n_on,
                          saved_vs_bypass=n_bypass - n_on, fraction_saved_vs_off=1-n_on/n_off,
                          seed=4906), indent=2))


if __name__ == '__main__':
    main()
