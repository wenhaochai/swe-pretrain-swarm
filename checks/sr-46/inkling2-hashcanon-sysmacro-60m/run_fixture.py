"""Usage: python3 -IB run_fixture.py [--mode both|on|off] [--candidate DIR].

Generate all inputs locally; train/score via unmodified production entrypoints.
The judge's --gpus 2 means two workers; CUDA_VISIBLE_DEVICES='' forces CPU.
Every invocation creates a fresh run-* beside this script; never reads /data.
"""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CAND = ROOT.parent / 'inkling2-sysmacro-hashcanon46'
BODY = '\n\n' + 'Use this synthetic catalog to record colored stones. ' * 4
SPECIAL = ['<|begin_of_text|>', '<|end_of_text|>', '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>', '<|eom_id|>', '<think>', '</think>', '<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>']


def rows(first, count):
    bos, eos, start, end, eot = SPECIAL[:5]
    for i in range(first, first + count):
        text = bos + start + 'system' + end + BODY + eot
        for j in range(3):
            label = f'stone-{i}-{j}-café'
            text += start + 'user' + end + '\nRecord ' + label + '.' + eot
            args = {'name': 'record_stone', 'arguments': {'label': label, 'bin': i % 5}}
            text += start + 'assistant' + end + '\n<tool_call>\n' + json.dumps(args, ensure_ascii=False) + '\n</tool_call>' + eot
        yield dict(id=f'synthetic-{i}', text=text + eos, repo_key=f'fixture-{i % 4}', instance_id=f'fixture-{i}', resolved=True)


def build(run):
    import numpy as np
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    data = run / 'data'
    train = data / 'train'; train.mkdir(parents=True)
    (data / 'tokenizer').mkdir()
    vocab = {s: i for i, s in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel(); tok.add_special_tokens(SPECIAL)
    tok.save(str(data / 'tokenizer/tokenizer.json'))
    ids, offsets = [], []
    with gzip.open(train / 'sessions.jsonl.gz', 'wt', encoding='utf-8') as dest:
        for row in rows(0, 32):
            text = row['text']; seq = tok.encode(text).ids
            assert tok.decode(seq, skip_special_tokens=False) == text
            offsets.append((len(ids), len(ids) + len(seq))); ids.extend(seq)
            dest.write(json.dumps(row) + '\n')
    np.array(ids, dtype='<u4').tofile(train / 'tokens.bin')
    np.save(train / 'offsets.npy', np.array(offsets, dtype='<i8'))
    with gzip.open(run / 'synthetic_score.jsonl.gz', 'wt', encoding='utf-8') as dest:
        for row in rows(99, 4):
            dest.write(json.dumps(row) + '\n')


def command(cmd, path, env):
    with path.open('w') as log:
        subprocess.run(list(map(str, cmd)), cwd='/workspace', env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    text = path.read_text()
    assert set(re.findall(r'\[audit\] rank=(\d) cuda=0 data_hits=0', text)) == {'0', '1'}, text[-2000:]
    return text


def check(run, dest, src, flag, log):
    import numpy as np
    import torch
    sys.path.insert(0, '/task')
    from nanotb.appl import decode_offsets
    from nanotb.score import assistant_spans, load_model, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
    ckpt = dest / 'ckpt'; cfg = json.loads((ckpt / 'config.json').read_text()); summary = cfg['train_summary']
    assert summary['steps'] == 4 and summary['n_system_bodies'] == 1 and sum(summary['probe_counts'][6:8]) > 0
    assert f'canon_d={flag} hydramem=source(rows=4096,dim=160)' in log and '[done] Inkling2Mini steps=4' in log
    nll = [float(v) for v in re.findall(r'args_nll=(\S+)', log)]
    assert len(nll) == 4 and all(math.isfinite(v) and v > 0 for v in nll), nll
    assert json.loads((ckpt / 'clock.jsonl').read_text().splitlines()[0])['world_size'] == 2
    m = load_model(str(src), str(ckpt), torch.device('cpu'))
    for c in (cfg['model'], m.model.c):
        assert bool(c['canon_d']) == bool(flag) and (c['hydramem_mode'], c['ngram_rows'], c['ngram_dim']) == ('source', 4096, 160)
    sd = torch.load(ckpt / 'model.pt', map_location='cpu', weights_only=True)
    keys = {k for k in sd if 'canon_d' in k}
    assert keys == ({f'layers.{i}.canon_d_{p}' for i in range(6) for p in ('gate', 'up')} if flag else set()), keys
    assert all(sd[k].shape == (4, 1, 192) and sd[k].isfinite().all() and sd[k].ne(0).any() for k in keys)
    assert set(m.tok.system_bodies) == {BODY}
    total = targets = 0
    with gzip.open(run / 'synthetic_score.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            text = json.loads(line)['text']; ids = m.tokenize(text)
            assert m.detokenize(ids) == text and ids.count(m.tok.system_bodies[BODY]) == 1
            off = decode_offsets(m, ids, text); np.testing.assert_array_equal(off, m.token_offsets(text))
            args = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
            assert len(args) == 3
            for a, b in args:
                hits = off[model_output_mask(text, off, [(a, b)])]; targets += len(hits)
                assert len(hits) and np.all((a < hits[:, 1]) & (hits[:, 1] <= b))
            total += span_bytes(text, args)
    s = json.loads((dest / 'score.json').read_text())
    assert s['sessions'] == 4 and s['bytes_tool_args'] == total and total > 0 and math.isfinite(s['bpb_tool_args']) and s['bpb_tool_args'] > 0
    assert all(s[k] for k in ('roundtrip_check', 'offsets_check', 'causal_check', 'stateless_check'))
    assert s['causal']['checks'] and not s['stateless']['skipped'] and not s['test_time_adaptation']
    assert all(s[k]['ranks'] == 2 and s[k]['max_diff'] == 0 for k in ('causal', 'stateless'))
    return dict(canon_d=flag, args_nll=nll, arg_bytes=total, arg_targets=targets, args_bpb=s['bpb_tool_args'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', choices=['both', 'on', 'off'], default='both'); ap.add_argument('--candidate', type=Path, default=CAND); a = ap.parse_args()
    src = a.candidate.resolve(); run = Path(tempfile.mkdtemp(prefix='run-', dir=ROOT)); print(run, flush=True)
    tmp = run / 'tmp'; tmp.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{ROOT}:/task', TMPDIR=str(tmp), HASHCANON_FIXTURE_ROOT=str(run), TOKENIZERS_PARALLELISM='false', RAYON_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TRITON_CACHE_DIR=str(tmp/'triton'), TORCHINDUCTOR_CACHE_DIR=str(tmp/'inductor'), TORCH_EXTENSIONS_DIR=str(tmp/'extensions'))
    os.environ.update(env); sys.dont_write_bytecode = True
    build(run)
    import socket
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    for flag in ({'both': [1, 0], 'on': [1], 'off': [0]}[a.mode]):
        dest = run / f'canon-{flag}'; dest.mkdir(); ckpt = dest / 'ckpt'
        log = command([sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1', f'--master-port={port}', '--nnodes=1', '--nproc-per-node=2', src/'train.py', '--data', run/'data', '--out', ckpt, '--canon_d', flag, *'--layers 6 --hidden 64 --mlp_dim 192 --heads 4 --kv_heads 2 --head_dim 16 --sliding_window 64 --d_rel 4 --rel_extent 64 --attn_res_block 3 --target_vocab 768 --tok_fit_docs 16 --tok_fit_max_mb 2 --seq_len 256 --batch 4 --max_steps 4 --swa_k 2 --swa_start .25 --holdout_docs 4 --compile 0 --preflight 0 --log_every 1'.split()], dest/'train.log', env)
        command([sys.executable, '-m', 'nanotb.score', '--submission', src, '--ckpt', ckpt, '--sessions', run/'synthetic_score.jsonl.gz', '--gpus', 2, '--stateless', '--max-window', 256, '--out', dest/'score.json'], dest/'score.log', env)
        summary = check(run, dest, src, flag, log); (dest/'verified.json').write_text(json.dumps(summary, indent=2)+'\n'); print(summary, flush=True)


if __name__ == '__main__':
    main()
