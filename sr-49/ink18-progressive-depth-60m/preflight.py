"""Distributed reduced-width trainer and official stateless scorer on disjoint train rows.

Run: python -I preflight.py /tmp/NEW_DIRECTORY
Defaults to two CPU ranks; use --ranks 8 to exercise the production shard count.
With --cuda each rank needs a GPU; scoring still uses one.
No full-size throughput or quality claim is implied by this wiring check.
"""
import argparse
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

RECIPE = Path(__file__).resolve().parent / 'recipe'
SOURCE = Path('/data/train')


def fixture(root):
    train = root / 'data/train'
    train.mkdir(parents=True)
    (train.parent / 'tokenizer').symlink_to('/data/tokenizer', target_is_directory=True)
    offsets = np.load(SOURCE / 'offsets.npy', allow_pickle=False, mmap_mode='r')
    tokens = np.memmap(SOURCE / 'tokens.bin', dtype=np.uint32, mode='r')
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    header = tok.encode('<|start_header_id|>assistant<|end_header_id|>', add_special_tokens=False).ids
    eot = tok.token_to_id('<|eot_id|>')
    def first_system(doc):
        ends = np.flatnonzero(doc[:16384] == eot)
        assert len(ends)
        return doc[:int(ends[0]) + 1]

    train_rows = 24
    spans, pos = [], 0
    with (train / 'tokens.bin').open('xb') as f:
        for lo, hi in offsets[:train_rows]:
            doc = tokens[lo:hi]
            for start in np.flatnonzero(doc == header[0]):
                if doc[start:start + len(header)].tolist() != header:
                    continue
                end = np.flatnonzero(doc[start:start + 240] == eot)
                if not len(end):
                    continue
                block = doc[start:start + int(end[0]) + 1]
                text = tok.decode(block.tolist(), skip_special_tokens=False)
                if '<tool_call>' in text and '"arguments"' in text:
                    block = np.concatenate([first_system(doc), block])
                    block.tofile(f)
                    spans.append((pos, pos + len(block)))
                    pos += len(block)
                    break
    if len(spans) < 12:
        raise RuntimeError('too few fitting turns')
    np.save(train / 'offsets.npy', np.asarray(spans, dtype=np.int64))
    panel = root / 'panel.jsonl'
    # Use short, complete assistant turns with real tool arguments from DIFFERENT rows.
    turns = re.compile(r'<\|start_header_id\|>assistant<\|end_header_id\|>.*?<\|eot_id\|>', re.S)
    panel_ids = []
    with gzip.open(SOURCE / 'sessions.jsonl.gz', 'rt') as src, panel.open('x') as f:
        for i, line in enumerate(itertools.islice(src, 128)):
            if i < train_rows:
                continue
            row = json.loads(line)
            for m in turns.finditer(row['text']):
                text = m.group()
                if len(text) <= 1400 and '<tool_call>' in text and '"arguments"' in text:
                    text = tok.decode(first_system(tokens[offsets[i, 0]:offsets[i, 1]]).tolist(), skip_special_tokens=False) + text
                    f.write(json.dumps({'id': row['id'], 'text': text}) + '\n')
                    panel_ids.append(i)
                    break
            if len(panel_ids) == 2:
                break
    if len(panel_ids) != 2:
        raise RuntimeError('too few held train tool-call turns')
    print(f'{len(spans)} fit turns from train rows [0,{train_rows}); panel train rows {panel_ids}; {pos} source fit tokens', flush=True)
    return panel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path, help='new directory, not under the submission')
    ap.add_argument('--cuda', action='store_true')
    ap.add_argument('--ranks', choices=(2, 8), type=int, default=2)
    a = ap.parse_args()
    root = a.work.resolve()
    if root.is_relative_to(RECIPE.parent):
        ap.error('work directory must be outside the submission')
    root.mkdir()
    panel = fixture(root)
    env = dict(os.environ, NANOTB_MODE='speedrun', NANOTB_TRAIN_SECONDS='3600',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH='/task')
    if not a.cuda:
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['GLOO_SOCKET_IFNAME'] = 'lo'
    ckpt = root / 'ckpt'
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1', '--master-port=29658', f'--nproc_per_node={a.ranks}',
           str(RECIPE / 'train.py'), '--out', str(ckpt), '--data', str(root / 'data'), '--max_steps', '2',
           '--seq_len', '128', '--batch', str(a.ranks), '--hidden', '64', '--mlp_dim', '192', '--heads', '4',
           '--kv_heads', '2', '--head_dim', '16', '--d_rel', '8', '--sliding_window', '32', '--rel_extent', '64',
           '--target_vocab', '512', '--tok_fit_docs', '24', '--stratify_shards', '2', '--holdout_docs', '0',
           '--swa_k', '0', '--warmup_steps', '1', '--log_every', '1', '--compile', '0']
    subprocess.run(cmd, check=True, env=env, cwd=root, timeout=420)
    clock = [json.loads(s) for s in (ckpt / 'clock.jsonl').read_text().splitlines()]
    config = json.loads((ckpt / 'config.json').read_text())
    assert clock[0]['world_size'] == a.ranks and config['train_summary']['steps'] == 2
    assert all(math.isfinite(v['loss']) and v['loss'] > 0 for v in config['train_summary']['step_curve'])
    assert config['train_summary']['depth_short_steps'] == 1
    assert any(v['args_nll'] > 0 for v in config['train_summary']['step_curve'])
    for k, v in dict(layers=18, loop_num_passes=1, xsa_mode="none",
                     unit_sconv=False, depth_heads=1).items():
        assert config['model'][k] == v, (k, config['model'][k], v)
    fitted = json.loads((ckpt / 'custom_tok.json').read_text())
    assert fitted['system_bodies'], 'macro not exercised in smoke'
    for line in panel.read_text().splitlines():
        assert any(body in json.loads(line)['text'] for body in fitted['system_bodies'])
    out = root / 'score.json'
    subprocess.run([sys.executable, '-m', 'nanotb.score', '--submission', str(RECIPE), '--ckpt', str(ckpt),
                    '--sessions', str(panel), '--out', str(out), '--gpus', '1' if a.cuda else '0',
                    '--stateless', '--max-window', '32768'], check=True, env=env, cwd=root, timeout=600)
    d = json.loads(out.read_text())
    assert d['sessions'] == 2 and d['bytes_tool_args'] > 0 and math.isfinite(d['bpb_tool_args'])
    assert all(d[k] for k in ('roundtrip_check', 'offsets_check', 'causal_check', 'stateless_check')), d
    assert not d['test_time_adaptation'] and not d['stateless']['skipped']
    print(f'PASS: {a.ranks} ranks, 18 layers, {d["bytes_tool_args"]} argument bytes; checks passed. Artifacts: {root}')


if __name__ == '__main__':
    main()
