"""Bounded, train-only CPU contract proof. Run: python -I preflight.py /tmp/new-workdir

Requires /task/nanotb, /data/train and the environment used by the trainer. Does not
invoke the official job runner. Raw text and checkpoints stay in the work directory.
"""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
RECIPE = HERE / 'recipe'
SOURCE = Path('/data/train')
TURN = re.compile(r'<\|start_header_id\|>assistant<\|end_header_id\|>.*?<\|eot_id\|>', re.S)
PREFIX = re.compile(r'^<\|begin_of_text\|><\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|><\|start_header_id\|>user<\|end_header_id\|>.*?<\|eot_id\|>', re.S)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_hashes(root):
    paths = [root / name for name in ('data/train/sessions.jsonl.gz', 'data/train/extra/a/sessions.jsonl.gz',
                                       'data/train/tokens.bin', 'data/train/offsets.npy', 'panel.jsonl')]
    return {str(p.relative_to(root)): digest(p) for p in paths}


def recipe_hashes():
    return {p.name: digest(p) for p in sorted(RECIPE.iterdir()) if p.is_file()}


def fixture(root):
    train = root / 'data/train'
    extra = train / 'extra/a'
    extra.mkdir(parents=True)
    (train.parent / 'tokenizer').symlink_to('/data/tokenizer', target_is_directory=True)
    tok = Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    forbidden_repos, forbidden_ids, forbidden_tasks, seen_texts = set(), set(), set(), []

    def repo(row):
        return re.sub('[^a-z0-9]+', '_', row['repo_key'].lower()).strip('_')

    def exclude(row):
        assert row['id'] and repo(row)
        forbidden_repos.add(repo(row))
        forbidden_ids.add(row['id'])
        if row.get('instance_id'):
            forbidden_tasks.add(row['instance_id'])
        seen_texts.append(row['text'])

    with gzip.open(SOURCE / 'extra/a/sessions.jsonl.gz', 'rt') as src, gzip.open(extra / 'sessions.jsonl.gz', 'wt') as dest:
        for ix, line in enumerate(itertools.islice(src, 24)):
            exclude(json.loads(line))
            dest.write(line)
        assert ix == 23

    native_rows, panel_rows, spans, pos = [], [], [], 0
    panel = root / 'panel.jsonl'
    with gzip.open(SOURCE / 'sessions.jsonl.gz', 'rt') as src, gzip.open(train / 'sessions.jsonl.gz', 'wt') as meta, (train / 'tokens.bin').open('xb') as out, panel.open('x') as scored:
        for ix, line in enumerate(itertools.islice(src, 128)):
            row = json.loads(line)
            text = row['text']
            prefix = PREFIX.match(text)
            if not prefix:
                continue
            is_fit = ix < 24
            if not is_fit and (repo(row) in forbidden_repos or row['id'] in forbidden_ids or row['instance_id'] in forbidden_tasks):
                continue
            for m in TURN.finditer(text, prefix.end()):
                turn = m.group()
                if len(turn) > 1400 or '<tool_call>' not in turn or '"arguments"' not in turn:
                    continue
                # Exclude literal repeated scoring turns across the entire fit/extra source pool.
                if not is_fit and any(turn in other for other in seen_texts):
                    continue
                crop = prefix.group() + turn
                if is_fit:
                    ids = tok.encode(crop, add_special_tokens=False).ids + [tok.token_to_id('<|end_of_text|>')]
                    assert tok.decode(ids[:-1], skip_special_tokens=False) == crop
                    np.array(ids, dtype=np.uint32).tofile(out)
                    spans.append((pos, pos + len(ids)))
                    pos += len(ids)
                    meta.write(json.dumps(dict(row, text=crop)) + '\n')
                    native_rows.append(ix)
                else:
                    scored.write(json.dumps({'id': row['id'], 'text': crop}) + '\n')
                    panel_rows.append(ix)
                exclude(row)
                break
            if len(panel_rows) == 2:
                break
    assert len(native_rows) >= 12 and len(panel_rows) == 2
    np.save(train / 'offsets.npy', np.asarray(spans, dtype=np.int64))
    return dict(native_fit_source_rows=native_rows, panel_source_rows=panel_rows,
                extra_source='train/extra/a/sessions.jsonl.gz', extra_prefix_rows=24,
                native_source_tokens=pos, panel_sha256=digest(panel), native_tokens_sha256=digest(train / 'tokens.bin'),
                panel_disjoint='Distinct source IDs and normalized repo_keys from all native fit rows and the complete extra prefix. Distinct native instance_id; no literal scored assistant turn in any of these full source sessions. Shared chat scaffolding is intentional.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path, help='new directory outside the submission')
    ap.add_argument('--fixture-only', action='store_true', help='create fixture only; no checkpoint or pass result')
    ap.add_argument('--resume-fixture', action='store_true', help='reuse a fixture created by --fixture-only')
    a = ap.parse_args()
    root = a.work.resolve()
    if root.is_relative_to(HERE) or (a.fixture_only and a.resume_fixture):
        ap.error('invalid work directory or mode')
    if not a.resume_fixture:
        root.mkdir(mode=0o700)
        split = fixture(root)
        split['fixture_file_sha256'] = fixture_hashes(root)
        (root / 'fixture.json').write_text(json.dumps(split, indent=2) + '\n')
    else:
        split = json.loads((root / 'fixture.json').read_text())
        assert fixture_hashes(root) == split['fixture_file_sha256']
    if a.fixture_only:
        return
    recipe = recipe_hashes()
    env = dict(os.environ, NANOTB_MODE='speedrun', NANOTB_TRAIN_SECONDS='3600',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='/task', CUDA_VISIBLE_DEVICES='', GLOO_SOCKET_IFNAME='lo')
    ckpt = root / 'ckpt'
    if ckpt.exists() or (root / 'proof.json').exists():
        raise FileExistsError('refusing to overwrite a prior run')
    flags = ['--max_steps', '8', '--seq_len', '128', '--batch', '4', '--hidden', '64', '--mlp_dim', '192', '--heads', '4',
             '--kv_heads', '2', '--head_dim', '16', '--d_rel', '8', '--sliding_window', '32', '--rel_extent', '64',
             '--target_vocab', '512', '--tok_fit_docs', '24', '--stratify_shards', '2', '--holdout_docs', '4',
             '--swa_k', '0', '--warmup_steps', '1', '--log_every', '1', '--compile', '0', '--extra_slot', '1']
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1', f'--master-port={port}', '--nproc_per_node=2',
           str(RECIPE / 'train.py'), '--out', str(ckpt), '--data', str(root / 'data'), *flags]
    started = time.monotonic()
    subprocess.run(cmd, check=True, env=env, cwd=root, timeout=480)
    train_process_s = time.monotonic() - started
    clock = [json.loads(s) for s in (ckpt / 'clock.jsonl').read_text().splitlines()]
    config = json.loads((ckpt / 'config.json').read_text())
    s = config['train_summary']
    assert clock[0]['world_size'] == 2 and s['steps'] == 8 and s['total_tokens'] == 4096
    assert [v['step'] for v in s['step_curve']] == list(range(1, 9))
    assert all(math.isfinite(v['loss']) and v['loss'] > 0 for v in s['step_curve'])
    assert any(v['args_nll'] > 0 for v in s['step_curve'])
    for k, v in dict(layers=18, loop_num_passes=1, xsa_mode='none', unit_sconv=False, depth_heads=1).items():
        assert config['model'][k] == v, (k, config['model'][k], v)
    fitted = json.loads((ckpt / 'custom_tok.json').read_text())
    assert fitted['system_bodies'] and all(any(body in json.loads(line)['text'] for body in fitted['system_bodies']) for line in (root / 'panel.jsonl').read_text().splitlines())
    used = s['extra_slot']
    assert used['enabled'] and used['reason'] == 'ok' and used['audit']['rich_bins']['128'] > 0, used
    assert used['rows'] == 32 and used['extra_rows'] == 2 and used['row_fraction'] == 1/16, used
    assert used['tokens'] == 4096 and used['extra_tokens'] == 256
    assert 16 <= used['extra_arg_targets'] <= used['extra_valid_targets'] <= 256 - used['extra_padding'], used
    assert used['extra_valid_targets'] < used['valid_targets'] <= used['tokens'] - used['padding']
    out = root / 'score.json'
    subprocess.run([sys.executable, '-m', 'nanotb.score', '--submission', str(RECIPE), '--ckpt', str(ckpt),
                    '--sessions', str(root / 'panel.jsonl'), '--out', str(out), '--gpus', '0', '--stateless', '--max-window', '32768'],
                   check=True, env=env, cwd=root, timeout=420)
    d = json.loads(out.read_text())
    assert d['sessions'] == 2 and d['bytes_tool_args'] > 0 and math.isfinite(d['bpb_tool_args']) and d['bpb_tool_args'] > 0
    # Independent denominator check for this panel's canonical, one-line JSON tool calls.
    arg_bytes = []
    for line in (root / 'panel.jsonl').read_text().splitlines():
        turns = TURN.findall(json.loads(line)['text'])
        sizes = [len(m[1].encode()) for turn in turns
                 for m in re.finditer(r'<tool_call>\n\{"name": "[^"]+", "arguments": (\{[^\n]*\})\}\n</tool_call>', turn)]
        assert len(sizes) == 1 and sizes[0] > 0
        arg_bytes.extend(sizes)
    assert sum(arg_bytes) == d['bytes_tool_args'] and math.isclose(d['bits_tool_args'] / sum(arg_bytes), d['bpb_tool_args'])
    assert d['model_tokens'] > 0 and d['scored_tokens'] == d['tokens'] - d['sessions']
    assert all(math.isfinite(d[k]) and d[k] > 0 for k in ('bits', 'bits_all', 'bits_tool_args'))
    assert d['gpus'] == 0 and d['offset_failures'] == d['roundtrip_failures'] == 0
    assert all(d[k] for k in ('roundtrip_check', 'offsets_check', 'causal_check', 'stateless_check')), d
    assert d['causal']['checks'] and not d['test_time_adaptation'] and not d['stateless']['skipped']
    assert recipe == recipe_hashes(), 'recipe changed during proof'
    proof = dict(status='pass', scope='local train-only bounded CPU scorer contract; not an official evaluation', fixture=split,
                 recipe_sha256=recipe, scorer_sha256=digest(Path('/task/nanotb/score.py')), bpb_module_sha256=digest(Path('/task/nanotb/bpb.py')),
                 train_flags=flags, world_size=2, steps=s['steps'], model_sequence_length=128, model_hidden=64, model_layers=18,
                 train_process_s=round(train_process_s, 3), trainer_wall_s=s['wall_s'], train_clock_s=s['clock_s'],
                 train_plus_score_process_s=round(time.monotonic()-started, 3), panel_arg_bytes=arg_bytes,
                 consumed_native_rows=used['rows']-used['extra_rows'], consumed_extra_rows=used['extra_rows'],
                 token_positions=s['total_tokens'], step_losses=[v['loss'] for v in s['step_curve']], extra_slot=used,
                 macro_bodies=len(fitted['system_bodies']), checkpoint_sha256=digest(ckpt / 'model.pt'), score=d,
                 limitations='Two cropped training-source sessions; neither a held-out benchmark nor a quality comparison. Reduced width/context/vocabulary, no CUDA/compile, one short stage, no SWA. No production throughput, deadline, larger pool or multistage claim.')
    (root / 'proof.json').write_text(json.dumps(proof, indent=2, allow_nan=False) + '\n')
    print(f'PASS: 32 packed rows, {used["extra_rows"]} actual substitutions; scorer contract on {d["bytes_tool_args"]} argument bytes. {root / "proof.json"}')


if __name__ == '__main__':
    main()
