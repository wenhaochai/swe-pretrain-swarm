# The shared fixture path comes from the outer driver; never pass it to train.py.
"""Train and score one schedule arm from the verified static control archive."""
import gzip
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import torch

repo, archive, data = [Path(s).resolve() for s in sys.argv[1:]]
here = Path(__file__).resolve().parent
seed = int(os.environ['CHECK_SEED']); assert seed in (56, 57)
arm = os.environ['CHECK_ARM']; assert arm in ('linear', 'air_peak', 'air_area')
manifest = json.loads((here.parent / 'static-span-pair/archives.json').read_text())['control']
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(archive.read_bytes()) == manifest['sha256']
PATCHED_TRAIN_SHA = 'a0e9858259e88f7c0e354041a99d0e2c29af80ebe2f69fe9295ec070375291cb'
BASE_FLAGS = '--max_steps 48 --warmup_steps 2 --seq_len 512 --batch 1 --layers 4 --hidden 128 --mlp_dim 256 --heads 2 --kv_heads 2 --target_vocab 8192 --tok_fit_docs 96 --tok_fit_slice_toks 4096 --tok_fit_max_mb 8 --ce_chunk 128 --compile 0 --log_every 1 --retok_max_s 3600'.split()

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as td:
    root = Path(td); src = root / 'payload'; src.mkdir(); ds = root / 'fixture'; out = root / 'ckpt'
    with tarfile.open(archive) as t:
        members = t.getmembers(); assert len(members) == 6 and {m.name for m in members} == set(manifest['members'])
        for m in members:
            assert m.isfile() and Path(m.name).name == m.name and m.name.endswith('.py')
            raw = t.extractfile(m).read(); assert sha(raw) == manifest['members'][m.name]; (src / m.name).write_bytes(raw)
    subprocess.run(['git', 'apply', str(here / 'train.patch')], cwd=src, check=True)
    assert sha((src / 'train.py').read_bytes()) == PATCHED_TRAIN_SHA

    sys.path[:0] = [str(src), '/task']
    import train
    base_peak = 0.02 * ((512.0 / 128.0) ** 0.5)

    def curve_sum(shape, lr_mult=1.0):
        tot = 0.0
        for s in range(1, 49):
            bm, stg = (1.0, s) if s <= 10 else ((1.0, s - 10) if s <= 34 else (2.0, s - 34))
            lr_s, _, _ = train.clock_wsd_schedule(
                step=s, t_frac=(s - 0.5) / 48.0, peak_lr=base_peak * lr_mult,
                warmup_steps=2, wsd_decay=0.78, min_lr_frac=0.015,
                batch_mult=bm, stage_steps=stg, crit_batch_exp=0.35, sde_ramp_steps=32,
                lr_decay_shape=shape,
            )
            tot += lr_s
        return tot

    lin_sum = curve_sum('linear', 1.0)
    air_sum = curve_sum('air', 1.0)
    area_mult = lin_sum / air_sum
    assert abs(curve_sum('air', area_mult) - lin_sum) < 1e-12

    # Verify ShardedSplitMuonH has zero decoupled weight decay on all Adam groups (MuonC/AdamC identity).
    assert 'weight_decay=0.0' in (src / 'optim_zero1.py').read_text()

    if arm == 'linear':
        arm_flags = ['--lr_decay_shape', 'linear', '--lr_mult', '1.0']
        lr_mult_used = 1.0; lr_sum = lin_sum
    elif arm == 'air_peak':
        arm_flags = ['--lr_decay_shape', 'air', '--lr_mult', '1.0']
        lr_mult_used = 1.0; lr_sum = air_sum
    else:
        arm_flags = ['--lr_decay_shape', 'air', '--lr_mult', repr(area_mult)]
        lr_mult_used = area_mult; lr_sum = curve_sum('air', area_mult)

    split = ds / 'train'; split.mkdir(parents=True); (ds / 'tokenizer.json').symlink_to(data / 'tokenizer/tokenizer.json')
    source_tokens = np.memmap(data / 'train/tokens.bin', np.uint32, 'r')
    source_offsets = np.load(data / 'train/offsets.npy', allow_pickle=False)[:112]
    edges = []; end = 0
    with (split / 'tokens.bin').open('xb') as f:
        for a, b in source_offsets:
            source_tokens[a:b].tofile(f); edges.append((end, end + int(b - a))); end += int(b - a)
    np.save(split / 'offsets.npy', np.asarray(edges, np.int64)); assert len(edges) == 112
    with gzip.open(data / 'train/sessions.jsonl.gz', 'rt') as f, gzip.open(split / 'sessions.jsonl.gz', 'wt') as g:
        for line in islice(f, len(edges)):
            row = json.loads(line); g.write(json.dumps({k: row.get(k) for k in ('resolved', 'repo_key', 'repo', 'instance_id')}) + '\n')

    env = dict(
        os.environ,
        NANOTB_MODE='speedrun',
        NANOTB_ROOT='/task',
        NANOTB_TOKENIZER=str(ds / 'tokenizer.json'),
        CUDA_VISIBLE_DEVICES='',
        GLOO_SOCKET_IFNAME='lo',
        OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false',
        RAYON_NUM_THREADS='1',
    )
    for k in ('NANOTB_TRAIN_SECONDS', 'CHECK_FIXTURE', 'CHECK_SEED', 'CHECK_ARM'):
        env.pop(k, None)
    cmd = [sys.executable, '-IB', '-m', 'torch.distributed.run', '--standalone', '--local-addr=127.0.0.1', '--nproc_per_node=2', '--no-python', sys.executable, '-IB', str(src / 'train.py'), '--data', str(ds), '--out', str(out), '--seed', str(seed), *BASE_FLAGS, *arm_flags]
    log = root / 'trainer.log'
    with log.open('w') as f:
        p = subprocess.Popen(cmd, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            p.wait(timeout=1200)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
    if p.returncode:
        raise RuntimeError(log.read_text()[-6000:])

    log_txt = log.read_text()
    logged_lrs = [float(x) for x in re.findall(r'step=\s*\d+\s+stg=.*?lr=([0-9.]+)', log_txt)]
    assert len(logged_lrs) == 48 and abs(sum(logged_lrs) - lr_sum) < 5e-4
    cfg = json.loads((out / 'config.json').read_text()); s = cfg['train_summary']
    assert s['pointer'] == {'enabled': False, 'saved': False} and not (out / 'pointer.pt').exists() and s['steps'] == 48 and not cfg['dyn_eval']['enabled']
    clock = [json.loads(x) for x in (out / 'clock.jsonl').read_text().splitlines()]
    steps = [x for x in clock if 'dt' in x]
    assert [x['step'] for x in steps] == list(range(1, 49)) and abs(steps[-1]['total'] - s['clock_s']) < .001 and clock[0]['world_size'] == 2
    assert '(112/112 docs,' in log_txt and cfg['model']['vocab'] == 8192

    from nanotb import score
    from nanotb.appl import decode_offsets
    from nanotb.bpb import token_bits, plan, window_len
    panels = {}
    for panel in ('third', 'fresh'):
        fixture = Path(os.environ['CHECK_FIXTURE']) / (panel + '.jsonl'); docs = score.read_sessions(str(fixture))
        device = torch.device('cpu'); path = str(src / 'model.py'); cap = 512
        r = score.worker(path, str(out), str(fixture), 0, 1, None, device=device, max_window=cap, causal=True, stateless=True)
        assert r['sessions'] == 48 and r['bytes_args'] > 0 and np.isfinite(r['bits_args']) and r['bits_args'] > 0
        assert r['causal']['ok'] and r['causal']['checks'] and r['stateless']['ok'] and not r['stateless']['skipped'] and not r['test_time_adaptation'] and not r['offset_failures'] and not r['roundtrip_failures']
        model = score.load_model(path, str(out), device); rows = []; targets = 0; assert not hasattr(model, 'pointer')
        if hasattr(model, 'eval'):
            model.eval()
        for doc in docs:
            text = doc['text']; ids = list(model.tokenize(text)); off = decode_offsets(model, ids, text)
            assert len(plan(len(ids), window_len(model, cap), model.bos_id, ids[0])) == 1
            spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
            mask = score.model_output_mask(text, off, spans); bits = token_bits(model, ids, device, max_window=cap)
            assert mask.any() and np.isfinite(bits[mask]).all()
            targets += int(mask.sum())
            rows.append([score.span_bytes(text, spans), float(bits[mask].sum())])
        assert sum(x[0] for x in rows) == r['bytes_args'] and abs(sum(x[1] for x in rows) - r['bits_args']) < 1e-6
        panels[panel] = dict(digest=sha(fixture.read_bytes()), bytes=r['bytes_args'], bits=r['bits_args'], bpb=r['bits_args'] / r['bytes_args'], arg_tokens=targets, tokens=r['tokens'], rows=rows, checks=len(r['causal']['checks']))
    print(json.dumps(dict(seed=seed, arm=arm, lr_mult=lr_mult_used, lr_sum=lr_sum, normalized_lr_sum=lr_sum / base_peak, source_tokens=end, panels=panels, vocab=cfg['model']['vocab'], tokenizer=sha((out / 'custom_tok.json').read_bytes()), stage=[x['steps'] for x in s['stages']], padded=s['total_tokens'], ema_used=s['ema']['used_ema'])))
