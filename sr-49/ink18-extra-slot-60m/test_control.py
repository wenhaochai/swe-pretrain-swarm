"""Reduced deterministic CPU replay against the unmodified job 5 source in this worktree.

python -I test_control.py NEW_WORK_DIRECTORY
Run with --phase base then --phase candidate to split the same test across invocations.
Only generated fixtures in the new directory are reused; no fitted assets in the recipe.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'ink18-system-macro-60m'


def run(work, arm):
    rec = (BASE if arm == 'base' else HERE) / 'recipe'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               RAYON_NUM_THREADS='1', PYTHONHASHSEED='0', PYTHONPATH='/task',
               NANOTB_MODE='speedrun', NANOTB_TRAIN_SECONDS='3600')
    cmd = [sys.executable, str(rec / 'train.py'), '--out', str(work / arm), '--data',
           str(work / 'data'), '--max_steps', '2', '--seq_len', '128', '--batch', '2',
           '--hidden', '64', '--mlp_dim', '192', '--heads', '4', '--kv_heads', '2',
           '--head_dim', '16', '--d_rel', '8', '--sliding_window', '32', '--rel_extent', '64',
           '--target_vocab', '512', '--tok_fit_docs', '24', '--stratify_shards', '2',
           '--holdout_docs', '0', '--swa_k', '0', '--warmup_steps', '1', '--log_every', '1',
           '--compile', '0']
    if arm != 'base':
        cmd += ['--extra_slot', '0']
    with (work / (arm + '.log')).open('x') as out:
        subprocess.run(cmd, cwd=work, env=env, stdout=out, stderr=subprocess.STDOUT,
                       check=True, timeout=360)


def compare(work):
    import torch
    a, b = [work / n for n in ('base', 'candidate')]
    # BPE ranks, special ids and fitted macro bodies must match, not just vocab size.
    load = lambda p: json.loads(p.read_text())
    assert load(a / 'custom_tok.json') == load(b / 'custom_tok.json')
    ac, bc = [load(p / 'config.json') for p in (a, b)]
    assert ac['model'] == bc['model']
    ac, bc = ac['train_summary'], bc['train_summary']
    for key in ('steps', 'total_tokens', 'conj_stats', 'selection', 'probe_counts', 'swa', 'val_curve'):
        assert ac[key] == bc[key], key
    for curve in (ac['step_curve'], bc['step_curve']):
        for row in curve:
            del row['clock_s']
    assert ac['step_curve'] == bc['step_curve'] and ac['steps'] == len(ac['step_curve']) == 2
    x, y = [torch.load(p / 'model.pt', map_location='cpu', weights_only=True) for p in (a, b)]
    assert x.keys() == y.keys() and x
    for key in x:
        assert x[key].dtype == y[key].dtype and torch.equal(x[key], y[key]), key
    print(json.dumps(dict(disabled_equals_job5=True, cpu_ranks=1, updates=ac['steps'],
                          packed_tokens=ac['total_tokens'], tensors_equal=len(x),
                          macro_tables_and_bpe_equal=True, curve_equal=True)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    ap.add_argument('--phase', choices=['base', 'candidate', 'both'], default='both')
    args = ap.parse_args()
    work = args.work.resolve()
    if work.is_relative_to(HERE.parent):
        ap.error('use a new scratch directory outside the worktree')
    if args.phase in ('base', 'both'):
        work.mkdir()
        spec = importlib.util.spec_from_file_location('job5_fixture', BASE / 'preflight.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.fixture(work)
        # Intentional poison pill: disabling must not depend on a valid extra stream.
        extra = work / 'data/train/extra/a'; extra.mkdir(parents=True)
        (extra / 'sessions.jsonl.gz').write_bytes(b'not a gzip stream')
        run(work, 'base')
    if args.phase in ('candidate', 'both'):
        run(work, 'candidate')
        compare(work)
