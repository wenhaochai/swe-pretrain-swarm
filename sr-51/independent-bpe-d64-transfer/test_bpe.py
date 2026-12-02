"""Synthetic, single-thread tests: no corpus, checkpoints, or fitted tokenizer needed."""
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import torch

import bpe


def test_selected_only_fit_retokenize_and_priors(tmp_path):
    torch.set_num_threads(1)
    bos, eos, held_only, train_only = '<|begin_of_text|>', '<|end_of_text|>', '<held>', '<fit>'
    source_file = tmp_path / 'source.json'
    source_file.write_text(json.dumps({
        'model': {'vocab': bpe._recipe().train._bytes_to_unicode()},
        'added_tokens': [{'id': i, 'content': s} for i, s in enumerate((bos, eos, held_only, train_only), 256)]}))
    dec = bpe.source_decoder(source_file)
    # Literal U+FFFD immediately before other text makes the judge delay emission;
    # four-byte UTF-8 unseen at fit must also share a single character interval.
    arg = '{"p":"α�x"}'
    prefix = '<|start_header_id|>assistant<|end_header_id|>\n'
    call = '<tool_call>\n{"name": "x", "arguments": ' + arg + '}\n</tool_call>'
    fit = train_only + '\n' + prefix + '<think>' + call + '</think>\n' + call + '<|eot_id|>'
    held = held_only + prefix + call.replace('α', '𐀀') + '<|eot_id|>'
    docs = [fit, held, fit]
    parts = [np.array([256, *s.encode('utf-8'), 257], np.uint32) for s in docs]
    src = np.concatenate(parts)
    ends = np.cumsum([0, *map(len, parts)])
    offsets = np.column_stack((ends[:-1], ends[1:]))
    selected = offsets[[0, 2]]
    tok = bpe.fit_tokenizer(src, selected, dec, target_vocab=320)
    assert held_only not in tok.special_tokens and train_only in tok.special_tokens
    path = str(tmp_path / 'fitted.json')
    tok.save(path)
    tok = type(tok).load(path)
    tokens, off = bpe.encode_train(tok, src, selected, dec)
    single = [tok.bos_id, *tok.encode(fit), tok.eos_id]
    np.testing.assert_array_equal(tokens, single * 2)
    np.testing.assert_array_equal(off, [[0, len(single)], [len(single), 2 * len(single)]])
    assert tokens.dtype == np.uint16

    def check_mask(text, expected):
        ids, mask, nb = bpe.encode_held(tok, text)
        assert tok.decode(ids) == text and ids.dtype == np.int64 and mask.dtype == bool
        # Judge selects tokens by LAST emitted character. A token straddling either
        # boundary may thus contribute a different byte length than the denominator.
        ranges = bpe.appl.decode_offsets(type('Decoder', (), {'detokenize': staticmethod(tok.decode)}),
                                         ids.tolist(), text)
        a = text.rindex(expected)
        expected_mask = [r > l and a <= r - 1 < a + len(expected) for l, r in ranges]
        np.testing.assert_array_equal(mask, expected_mask)
        assert nb == len(expected.encode('utf-8'))
        return ids[mask]

    held_text = bpe.held_text(src, offsets[1], dec)
    assert held_text == bos + held
    check_mask(held_text, arg.replace('α', '𐀀'))
    fit_args = check_mask(bos + fit, arg)
    counts, arg_counts = bpe.prior_counts(tok, tokens, off)
    np.testing.assert_array_equal(counts, 2 * np.bincount(single[1:], minlength=tok.vocab_size))
    np.testing.assert_array_equal(arg_counts, 2 * np.bincount(fit_args, minlength=tok.vocab_size))
    u0, u7, meta = bpe.prior_biases(tok, tokens, off)
    raw = torch.from_numpy(np.log1p(counts)).float()
    for seed in (0, 1):
        assert torch.equal(u0[seed], raw - raw.mean())
        assert meta['all'][str(seed)]['targets'] == 2 * (len(single) - 1)
    assert torch.equal(u7, torch.from_numpy(np.log((arg_counts + 8) / (arg_counts + 8).sum()).astype('float32')))
    assert meta['args8']['targets'] == 2 * len(fit_args)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        test_selected_only_fit_retokenize_and_priors(Path(work))
    print('BPE_OK selected TRAIN fit/encode, production priors, judge IDs/mask/bytes')
