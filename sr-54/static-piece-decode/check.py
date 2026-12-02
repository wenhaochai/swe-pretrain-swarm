"""Verify CopyTikTok.decode piece-table equivalence and time judge Phase-1 + complete score.worker."""
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RECIPE_REL = 'sr-53/macro-static-trunk/recipe'
CAND_RECIPE = HERE.parents[1] / RECIPE_REL
sys.path.insert(0, '/task')
from nanotb.appl import decode_offsets
from nanotb import score as S


def timed(fn):
    w0, c0 = time.perf_counter_ns(), time.process_time_ns()
    out = fn()
    return out, [(time.perf_counter_ns() - w0) / 1e6, (time.process_time_ns() - c0) / 1e6]


def load_mod(name, path):
    sdir = str(path.parent)
    added = sdir not in sys.path
    if added:
        sys.path.insert(0, sdir)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added:
            sys.path.remove(sdir)


def main(tmp: Path):
    parent_dir = tmp / 'parent_recipe'
    parent_dir.mkdir()
    ref = 'b16c18d1:' + RECIPE_REL
    names = subprocess.check_output(['git', '-C', str(HERE), 'ls-tree', '--full-tree', '--name-only', ref], text=True).splitlines()
    assert len(names) == 6 and all('/' not in n and n.endswith('.py') for n in names)
    for name in names:
        (parent_dir / name).write_bytes(subprocess.check_output(['git', '-C', str(HERE), 'show', f'{ref}/{name}']))

    sys.path.insert(0, str(CAND_RECIPE))
    import train as T

    src, off = T.load_source_tokens('/data/train')
    dec = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    held = set(np.random.default_rng((0, 9911)).choice(len(off), min(128, len(off) // 8), replace=False))
    tok = T.fit_copy_tokenizer(src, off, dec, 4096, 96, 0, exclude_src_set=held, slice_toks=1024, max_mb=4)
    ckpt = tmp / 'ckpt'
    ckpt.mkdir()
    tok_path = ckpt / 'custom_tok.json'
    tok.save(str(tok_path))

    pmod = load_mod('parent_model_piece', parent_dir / 'model.py')
    cmod = load_mod('cand_model_piece', CAND_RECIPE / 'model.py')
    ptok = pmod.CopyTikTok.load(str(tok_path))
    ctok = cmod.CopyTikTok.load(str(tok_path))

    # 1. Exhaustive singleton + split-UTF8 + edge + negative-index + iterator checks
    V = ptok.vocab_size
    split_ids = [i for i in range(V) if ctok.ps[i] is None]
    valid_ids = [i for i in range(V) if ctok.ps[i] is not None]
    assert len(split_ids) > 0 and len(valid_ids) > 0
    for i in range(V):
        assert ptok.decode([i]) == ctok.decode([i]) == ctok.decode((i,)) == ctok.decode(iter([i]))
    assert ptok.decode([]) == ctok.decode([]) == ctok.decode(()) == ctok.decode(iter([])) == ''
    assert ptok.decode([-1]) == ctok.decode([-1])
    assert ptok.decode([-1, -2]) == ctok.decode([-1, -2])

    # All pairs among split UTF-8 bytes + sampled valid IDs + literal U+FFFD / NUL / emoji / escapes
    probe_pool = split_ids[:48] + valid_ids[:32]
    pair_checks = 0
    for a in probe_pool:
        for b in probe_pool:
            assert ptok.decode([a, b]) == ctok.decode([a, b]) == ctok.decode((a, b))
            pair_checks += 1
    rng = np.random.default_rng(35448)
    for ln in (1, 2, 3, 4, 7, 16):
        for _ in range(200):
            seq = rng.integers(0, V, size=ln).tolist()
            assert ptok.decode(seq) == ctok.decode(seq) == ctok.decode(tuple(seq)) == ctok.decode(np.asarray(seq))
    edge_texts = ['', '\x00', '�', 'a�b', '🧑🏽‍💻汉字\\n\\t"', '<|begin_of_text|>' + cmod.SYSTEM_HEADER]
    for s in edge_texts:
        ids = ptok.encode(s)
        assert ids == ctok.encode(s)
        assert ptok.decode(ids) == ctok.decode(ids) == s
        off_a = decode_offsets(type('W', (), {'detokenize': ptok.decode})(), ids, s)
        off_b = decode_offsets(type('W', (), {'detokenize': ctok.decode})(), ids, s)
        assert (off_a is None) == (off_b is None)
        if off_a is not None:
            assert np.array_equal(off_a, off_b)

    # 2. Phase-1 preparation timing on 8 evenly spaced whole train sessions
    sub_idx = np.linspace(0, len(off) - 1, 8, dtype=int)
    prep_sessions = []
    for k, idx in enumerate(sub_idx):
        s = dec.decode_body(src, int(off[idx, 0]), int(off[idx, 1]))[0]
        prep_sessions.append({'id': f'train_{int(idx)}', 'text': s})

    def run_phase1(tk):
        wrap = type('Wrap', (), {'tokenize': tk.encode, 'detokenize': tk.decode})()
        out = []
        for sess in prep_sessions:
            text = sess['text']
            ids = list(wrap.tokenize(text))
            assert wrap.detokenize(ids) == text
            spans = S.assistant_spans(text)
            offs = decode_offsets(wrap, ids, text)
            assert offs is not None and len(offs) == len(ids)
            mo = S.model_output_mask(text, offs, spans)
            tcs = S.tool_call_spans(text, spans)
            mt = mo & S.model_output_mask(text, offs, tcs) if tcs else np.zeros(len(ids), bool)
            ags = S.tool_args_spans(text, tcs)
            ma = mt & S.model_output_mask(text, offs, ags) if ags else np.zeros(len(ids), bool)
            out.append((ids, offs, mo, mt, ma))
        return out

    prep_pairs = []
    ref_prep = None
    for k in range(6):
        row = [None, None]
        outs = [None, None]
        for j in (k % 2, 1 - k % 2):
            outs[j], row[j] = timed(lambda tk=(ptok, ctok)[j]: run_phase1(tk))
        for (ia, oa, moa, mta, maa), (ib, ob, mob, mtb, mab) in zip(outs[0], outs[1]):
            assert ia == ib and np.array_equal(oa, ob) and np.array_equal(moa, mob) and np.array_equal(mta, mtb) and np.array_equal(maa, mab)
        if ref_prep is None:
            ref_prep = outs[0]
        prep_pairs.append(row)

    # 3. Complete unchanged nanotb.score.worker + aggregate on 2 train-only sessions with argument spans
    cfg_model = dict(
        cmod.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=int(ctok.token_to_id('<|eot_id|>')),
        layers=2,
        hidden=64,
        mlp_dim=128,
        heads=2,
        kv_heads=2,
        gate_groups=2,
        head_dim=32,
        rope_dim=16,
        seq_len=512,
        short_window=256,
        window_schedule=None,
    )
    model = cmod.MHGAU(cfg_model).eval()
    model.reset_parameters(35448)
    torch.save(model.state_dict(), ckpt / 'model.pt')
    (ckpt / 'config.json').write_text(json.dumps({'model': cfg_model}))

    score_sess_path = tmp / 'train_score_sessions.jsonl.gz'
    picked = 0
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt', encoding='utf-8') as fin, gzip.open(score_sess_path, 'wt', encoding='utf-8') as fout:
        for line in fin:
            rec = json.loads(line)
            txt = rec['text']
            if 4000 <= len(txt) <= 18000:
                sp = S.assistant_spans(txt)
                ag = S.tool_args_spans(txt, S.tool_call_spans(txt, sp))
                if ag:
                    fout.write(json.dumps({'id': rec['id'], 'text': txt}) + '\n')
                    picked += 1
                    if picked == 2:
                        break
    assert picked == 2

    worker_pairs = []
    agg_ref = None
    for k in range(6):
        row = [None, None]
        aggs = [None, None]
        for j in (k % 2, 1 - k % 2):
            sub_dir = (parent_dir, CAND_RECIPE)[j]
            part_file = tmp / f'part_{k}_{j}.json'
            def run_worker(sd=str(sub_dir), pf=str(part_file)):
                t0 = time.perf_counter()
                part = S.worker(sd, str(ckpt), str(score_sess_path), 0, 1, pf,
                                device=torch.device('cpu'), causal=True, max_window=512, stateless=True, tta=False)
                return S.aggregate([part], 0, time.perf_counter() - t0), part
            (aggs[j], part), row[j] = timed(run_worker)
            assert part['roundtrip_failures'] == [] and part['offset_failures'] == []
            assert part['causal']['ok'] and part['stateless']['ok'] and not part['stateless'].get('skipped', False)
        for key in ('sessions', 'tokens', 'scored_tokens', 'model_tokens', 'bytes', 'bytes_all', 'bytes_tool', 'bytes_args',
                    'bits', 'bits_all', 'bits_tool', 'bits_args', 'bpb', 'bpb_all', 'bpb_tool_calls', 'bpb_tool_args'):
            if key in aggs[0]:
                assert aggs[0][key] == aggs[1][key], (key, aggs[0][key], aggs[1][key])
        if agg_ref is None:
            agg_ref = {k: aggs[0][k] for k in ('sessions', 'tokens', 'bytes_args', 'bits_args', 'bpb_tool_args') if k in aggs[0]}
        worker_pairs.append(row)

    print(json.dumps(dict(
        vocab_size=V,
        valid_utf8_pieces=len(valid_ids),
        split_utf8_pieces=len(split_ids),
        pair_checks=pair_checks,
        prep_docs=len(prep_sessions),
        prep_tokens=sum(len(x[0]) for x in ref_prep),
        prep_arg_tokens=sum(int(x[4].sum()) for x in ref_prep),
        prep_ms=prep_pairs,
        worker_summary=agg_ref,
        worker_ms=worker_pairs,
    )), flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
