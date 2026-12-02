"""CPU regression: fit only the tokenizer; exercise production retok and score loading."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train as T
import model as M
from nanotb.appl import decode_offsets
from nanotb.bpb import causal_check, stateless_probe_init, stateless_probe_check
from nanotb.score import assistant_spans, model_output_mask


def check(root):
    bos, eos, sh, eh, eot = T.CANONICAL_SPECIALS[:5]
    header = M.SYSTEM_HEADER
    body = 'é界\n' * 54
    rare = 'r' * 140
    user, assistant = sh + 'user' + eh, sh + 'assistant' + eh
    nested = 'n' * 140 + assistant + '<tool_call>'
    tail = assistant + '\n<tool_call>\n{"name": "test", "arguments": {"x":"🙂"}}\n</tool_call>' + eot
    docs = ([bos + header + body + eot + tail + eos] * 4
            + [header + rare + eot] * 3 + [user + rare + eot] * 4
            + [header + rare] * 4 + [header + nested + eot] * 4)
    # Synthetic source vocabulary: byte alphabet plus the template's delimiters.
    spec = {s: 256 + i for i, s in enumerate(T.CANONICAL_SPECIALS)}
    raw = {'model': {'vocab': T._bytes_to_unicode()},
           'added_tokens': [{'id': i, 'content': s} for s, i in spec.items()]}
    src_file = root / 'source.json'
    src_file.write_text(json.dumps(raw))
    src = T.SourceDecoder(str(src_file))
    source = M.CopyTikTok(M.COPY_BPE_PAT, {bytes([i]): i for i in range(256)},
                          spec, 256 + len(spec), spec[bos], spec[eos])
    seqs = source.encode_batch(docs)
    bounds = np.cumsum([0] + list(map(len, seqs)))
    offs = np.column_stack([bounds[:-1], bounds[1:]])
    flat = np.concatenate(seqs).astype(np.uint32)
    tok = T.fit_copy_tokenizer(flat, offs, src, 512, len(docs), 0)
    assert set(tok.system_bodies) == {body}
    macro = tok.system_bodies[body]
    assert macro < tok.vocab_size <= 512
    assert macro not in set(tok.special_tokens.values()) | set(tok.mergeable_ranks.values())
    # Exercise the rank-zero save -> fresh model.load path with a small random LM.
    tok.save(str(root / 'custom_tok.json'))
    cfg = dict(M.CONFIG, vocab=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
               hidden=32, inter=64, heads=4, kv_heads=2, head_dim=8, d_rel=4,
               rel_extent=32, seq_len=64, layers=6, loop_start=1, loop_end=5,
               n_layers_per_attn_res_block=1)
    net = M.Inkling2Mini(cfg)
    net.init_weights(0)
    torch.save(net.state_dict(), root / 'model.pt')
    (root / 'config.json').write_text(json.dumps({'model': cfg}))
    w = M.load(str(root), 'cpu')
    misses = ['', header + body, header + body[:-1] + eot, header + body + '!' + eot,
              user + body + eot, assistant + body + eot, 'x' + header + body + eot,
              header + 'other' + eot + header + body + eot]
    assert tok.encode_batch([]) == []
    for s in misses:
        assert w.tokenize(s) == tok._enc.encode(s, allowed_special='all')
    for start in ['', bos]:
        prefix = start + header + body + eot
        s = prefix + tail
        ids = w.tokenize(s)
        assert ids == tok.encode_batch([s])[0] == w.tokenize(prefix) + w.tokenize(tail)
        assert w.tokenize(prefix + body) == w.tokenize(prefix) + w.tokenize(body)
        assert ids.count(macro) == 1 and ids[ids.index(macro) + 1] == tok.special_tokens[eot]
        assert w.detokenize(ids) == s and w.detokenize([macro]) == body
        off = w.token_offsets(s)
        assert np.array_equal(off, decode_offsets(w, ids, s))
        assert off[ids.index(macro)] == (len(start + header), len(start + header + body))
        assert not model_output_mask(s, np.array(off), assistant_spans(s))[ids.index(macro)]
        tag = T.ToolArgsTokenTagger(tok)
        assert tag.tag_session_slice(np.asarray(ids), 0, len(ids))[ids.index(macro)] == 1
        assert (tag.phi_arr[macro], tag.bij_lut[macro], tag.canon_lut[macro]) == (-1, -1, macro)

    args = SimpleNamespace(max_steps=1, seq_len=64, batch=1, out=str(root))
    data, bounds, idxs, tmp, _ = T.retokenize_corpus_parallel(flat, offs, src, tok, args, 0, 1, False)
    try:
        for i, (lo, hi) in zip(idxs, bounds):
            assert list(data[lo:hi]) == w.tokenize(docs[i])
    finally:
        T._cleanup_retok_dir(tmp, 0)
    probe = stateless_probe_init(w, ids, 'cpu')
    causal = causal_check(w, ids, 'cpu')
    static = stateless_probe_check(w, probe, 'cpu')
    assert causal['ok'] and static['ok'], (causal, static)
    print('PASS: fitting, retokenization, score reload, role, UTF-8, offsets;',
          'causal max_diff', causal['max_diff'], 'stateless max_diff', static['max_diff'])


def check_train_sample():
    # Compare identical fitted BPE ranks, toggling only context compression.
    flat, offs = T.load_source_tokens('/data/train')
    src = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    tok = T.fit_copy_tokenizer(flat, offs, src, 32768, 128, 0)
    plain = M.CopyTikTok(tok.pat_str, tok.mergeable_ranks, tok.special_tokens,
                         tok.vocab_size, tok.bos_id, tok.eos_id)
    tagger = T.ToolArgsTokenTagger(tok)
    matched = sessions = arg_tokens = 0
    from nanotb.score import tool_call_spans, tool_args_spans
    for i in np.linspace(0, len(offs) - 1, 8, dtype=int):
        text, hb, he = src.decode_body(flat, *map(int, offs[i]))
        text = ('<|begin_of_text|>' if hb else '') + text + ('<|end_of_text|>' if he else '')
        outputs = []
        for enc in (plain, tok):
            ids = np.asarray(enc.encode(text))
            assert enc.decode(ids) == text
            spans = np.asarray(enc.token_offsets(text))
            cats = tagger.tag_session_slice(ids, 0, len(ids))
            # Hindsight copy-source (8) can label either context or thinking;
            # compare the visible reply/tool/arguments independently of copy status.
            cats[cats == 7] = 6
            assistant = assistant_spans(text)
            tools = tool_call_spans(text, assistant)
            args = tool_args_spans(text, tools)
            mask = model_output_mask(text, spans, assistant)
            outputs.append((ids[mask], spans[mask], cats[mask],
                            model_output_mask(text, spans, tools)[mask],
                            model_output_mask(text, spans, args)[mask]))
        assert all(np.array_equal(a, b) for a, b in zip(*outputs))
        for macro in tok.system_bodies.values():
            assert np.all(cats[ids == macro] == 1)
        matched += int(any(m in ids for m in tok.system_bodies.values()))
        arg_tokens += int(outputs[1][-1].sum())
        sessions += 1
    assert matched and arg_tokens
    print(f'PASS: train-only tagger/score masks, {matched}/{sessions} macro hits, {arg_tokens} argument tokens')


if __name__ == '__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))
    if '--real-train-sample' in sys.argv:
        check_train_sample()
