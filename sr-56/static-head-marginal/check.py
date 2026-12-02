# The shared fixture path comes from the outer driver; never pass it to train.py.
"""Train and score one head-marginal arm (none vs loss_weighted vs args_only) on top of --repo_norm_q 0."""
import gzip
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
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
arm = os.environ['CHECK_ARM']; assert arm in ('none', 'loss_weighted', 'args_only')
manifest = json.loads((here.parent / 'static-span-pair/archives.json').read_text())['control']
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(archive.read_bytes()) == manifest['sha256']
PATCHED_SHAS = {
    'model.py': '6bf5eb7dcb7928d45413c96a091955b1472c8f98b3549cfe10139c70973a8919',
    'cuda_kernels.py': 'b0024e95ccdadc9f9c3b7a75a5e2dba560d1c72c4da3c4e791f617e038de90b5',
    'train.py': '48c183e6cafa0df52ec669e54a1a37d8a8e511ca40b7794523aef7344b83c285',
}
BASE_FLAGS = '--max_steps 48 --warmup_steps 2 --seq_len 512 --batch 1 --layers 4 --hidden 128 --mlp_dim 256 --heads 2 --kv_heads 2 --target_vocab 8192 --tok_fit_docs 96 --tok_fit_slice_toks 4096 --tok_fit_max_mb 8 --ce_chunk 128 --compile 0 --log_every 1 --retok_max_s 3600 --repo_norm_q 0 --head_marginal_mass 8.0'.split()

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory(dir='/tmp') as td:
    root = Path(td); src = root / 'payload'; src.mkdir(); ds = root / 'fixture'; out = root / 'ckpt'
    with tarfile.open(archive) as t:
        members = t.getmembers(); assert len(members) == 6 and {m.name for m in members} == set(manifest['members'])
        for m in members:
            assert m.isfile() and Path(m.name).name == m.name and m.name.endswith('.py')
            raw = t.extractfile(m).read(); assert sha(raw) == manifest['members'][m.name]; (src / m.name).write_bytes(raw)
    subprocess.run(['git', 'apply', str(here / 'recipe.patch')], cwd=src, check=True)
    for fn, exp_sha in PATCHED_SHAS.items():
        assert sha((src / fn).read_bytes()) == exp_sha, fn

    split = ds / 'train'; split.mkdir(parents=True); (ds / 'tokenizer.json').symlink_to(data / 'tokenizer/tokenizer.json')
    source_tokens = np.memmap(data / 'train/tokens.bin', np.uint32, 'r')
    source_offsets = np.load(data / 'train/offsets.npy', allow_pickle=False)[:112]
    edges = []; end = 0
    with (split / 'tokens.bin').open('xb') as f:
        for a, b in source_offsets:
            source_tokens[a:b].tofile(f); edges.append((end, end + int(b - a))); end += int(b - a)
    offs_np = np.asarray(edges, np.int64)
    np.save(split / 'offsets.npy', offs_np); assert len(edges) == 112
    with gzip.open(data / 'train/sessions.jsonl.gz', 'rt') as f, gzip.open(split / 'sessions.jsonl.gz', 'wt') as g:
        for line in islice(f, len(edges)):
            row = json.loads(line)
            g.write(json.dumps({k: row.get(k) for k in ('resolved', 'repo_key', 'repo', 'instance_id')}) + '\n')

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
    cmd = [sys.executable, '-IB', '-m', 'torch.distributed.run', '--standalone', '--local-addr=127.0.0.1', '--nproc_per_node=2', '--no-python', sys.executable, '-IB', str(src / 'train.py'), '--data', str(ds), '--out', str(out), '--seed', str(seed), *BASE_FLAGS, '--head_marginal', arm]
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

    cfg = json.loads((out / 'config.json').read_text()); s = cfg['train_summary']
    sel = s['selection']; hm = s['head_marginal']
    assert sel['use_repo'] and sel['use_res'] and not sel['meta_pending_s1'] and not sel['repo_norm_q']
    assert hm['mode'] == arm and cfg['model']['use_head_bias'] == (arm != 'none')
    sd = torch.load(out / 'model.pt', map_location='cpu')
    assert ('head_bias' in sd) == (arm != 'none')
    assert s['pointer'] == {'enabled': False, 'saved': False} and not (out / 'pointer.pt').exists() and s['steps'] == 48 and not cfg['dyn_eval']['enabled']
    clock = [json.loads(x) for x in (out / 'clock.jsonl').read_text().splitlines()]
    steps = [x for x in clock if 'dt' in x]
    assert [x['step'] for x in steps] == list(range(1, 49)) and abs(steps[-1]['total'] - s['clock_s']) < .001 and clock[0]['world_size'] == 2
    assert '(112/112 docs,' in log.read_text() and cfg['model']['vocab'] == 8192

    sys.path[:0] = ['/task']
    from nanotb import score
    from nanotb.appl import decode_offsets
    from nanotb.bpb import token_bits, plan, window_len
    panels = {}
    for panel, exp_sessions in (('third', 48), ('fresh', 48), ('long', 32)):
        fixture = Path(os.environ['CHECK_FIXTURE']) / (panel + '.jsonl'); docs = score.read_sessions(str(fixture))
        device = torch.device('cpu'); path = str(src / 'model.py'); cap = 512
        r = score.worker(path, str(out), str(fixture), 0, 1, None, device=device, max_window=cap, causal=True, stateless=True)
        assert r['sessions'] == exp_sessions and r['bytes_args'] > 0 and np.isfinite(r['bits_args']) and r['bits_args'] > 0
        assert r['causal']['ok'] and r['causal']['checks'] and r['stateless']['ok'] and not r['stateless']['skipped'] and not r['test_time_adaptation'] and not r['offset_failures'] and not r['roundtrip_failures']
        model = score.load_model(path, str(out), device); rows = []; targets = 0; multi = 0; assert not hasattr(model, 'pointer')
        if hasattr(model, 'eval'):
            model.eval()
        for doc in docs:
            text = doc['text']; ids = list(model.tokenize(text)); off = decode_offsets(model, ids, text)
            windows = plan(len(ids), window_len(model, cap), model.bos_id, ids[0])
            if panel in ('third', 'fresh'):
                assert len(windows) == 1
            elif len(windows) > 1:
                multi += 1
            spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
            mask = score.model_output_mask(text, off, spans); bits = token_bits(model, ids, device, max_window=cap)
            assert mask.any() and np.isfinite(bits[mask]).all()
            targets += int(mask.sum())
            rows.append([score.span_bytes(text, spans), float(bits[mask].sum())])
        if panel == 'long':
            assert multi > 0
        assert sum(x[0] for x in rows) == r['bytes_args'] and abs(sum(x[1] for x in rows) - r['bits_args']) < 1e-6
        panels[panel] = dict(digest=sha(fixture.read_bytes()), bytes=r['bytes_args'], bits=r['bits_args'], bpb=r['bits_args'] / r['bytes_args'], arg_tokens=targets, tokens=r['tokens'], rows=rows, multi=multi, checks=len(r['causal']['checks']))
    print(json.dumps(dict(seed=seed, arm=arm, head_marginal=hm, selection_train=sel, source_tokens=end, panels=panels, vocab=cfg['model']['vocab'], tokenizer=sha((out / 'custom_tok.json').read_bytes()), stage=[x['steps'] for x in s['stages']], padded=s['total_tokens'], ema_used=s['ema']['used_ema'])))
