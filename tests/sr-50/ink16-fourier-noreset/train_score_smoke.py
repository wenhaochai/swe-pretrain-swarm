"""python -I train_score_smoke.py EXISTING_FIXTURE_ROOT NEW_OUTPUT_DIR (Linux setpriv/Landlock)."""
import gzip
import hashlib
import itertools
import json
import math
import os
import re
from pathlib import Path
import shutil
import socket
import subprocess
import sys

HERE = Path(__file__).resolve()
RECIPE = HERE.parents[3] / 'sr-50' / HERE.parent.name
FLAGS = '''--max_steps 6 --batch 2 --seq_len 512 --hidden 32 --mlp_dim 96
--heads 2 --kv_heads 1 --head_dim 16 --sliding_window_size 128 --target_vocab 1024
--tok_fit_docs 24 --tok_fit_slice_toks 512 --val_eval_docs 2 --seen_eval_docs 1
--warmup_steps 2 --ema_start 0.5 --pema_start 0.5 --pema_every 1
--extra_target_tokens 16384 --extra_workers 2 --compile 0 --log_every 1'''.split()


def prepare(fixture, out):
    import numpy as np
    primary = Path('/data/train')
    train = out / 'data/train'
    extra = train / 'extra/a'
    extra.mkdir(parents=True)
    src = fixture / 'data/train'
    for name in ('offsets.npy', 'tokens.bin', 'sessions.jsonl.gz'):
        shutil.copyfile(src / name, train / name)
    offsets = np.load(train / 'offsets.npy')
    assert offsets.shape == (24, 2) and np.array_equal(offsets, np.load(primary/'offsets.npy', mmap_mode='r')[:24])
    tokens = (train/'tokens.bin').read_bytes()
    with (primary/'tokens.bin').open('rb') as f:
        assert len(tokens) == 4 * offsets[-1, 1] and tokens == f.read(len(tokens))
    with gzip.open(primary/'sessions.jsonl.gz', 'rb') as f, gzip.open(train/'sessions.jsonl.gz', 'rb') as g:
        first = list(itertools.islice(f, 24))
        assert list(g) == first
        ids = {json.loads(line)['id'] for line in first}
        held = [json.loads(next(f)) for _ in range(2)]
    score_file = out / 'score_sessions.jsonl'
    shutil.copyfile(fixture / score_file.name, score_file)
    clips = [json.loads(line) for line in score_file.read_text().splitlines()]
    assert len(clips) == 2
    for row, full in zip(clips, held, strict=True):
        assert row['id'] == full['id'] and row['text'] in full['text'] and row['id'] not in ids
        ids.add(row['id'])
    # Exercise real asynchronous discovery/selection/sampling without scanning the full extra corpus.
    with gzip.open(primary/'extra/a/sessions.jsonl.gz', 'rb') as f, (extra/'sessions.jsonl').open('wb') as dst:
        for _ in range(16):
            line = next(f); sid = json.loads(line)['id']; assert sid not in ids
            ids.add(sid); dst.write(line)
    assert len(ids) == 42


def launch(fixture, out):
    out.mkdir(); (out/'tmp').mkdir(); (out/'home').mkdir()
    prepare(fixture, out)
    # Neither /data nor its backing source directories are granted. The scorer and all
    # trainer descendants inherit the kernel read allowlist; tokenizer assets are separate.
    paths = ['/usr', '/etc', '/sys', '/proc', '/dev', '/task',
             sys.prefix, sys.base_prefix, RECIPE, HERE.parent, out]
    access = 'read-file,read-dir'
    cmd = ['setpriv', '--no-new-privs', '--landlock-access', f'fs:{access}']
    for path in paths:
        cmd += ['--landlock-rule', f'path-beneath:{access}:{path}']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', GLOO_SOCKET_IFNAME='lo', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TORCH_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='/task',
               NANOTB_TOKENIZER='/task/tokenizer/tokenizer.json', NANOTB_SMOKE_SMALL='0',
               TRITON_INTERPRET='0', NANOTB_MODE='speedrun', HOME=str(out/'home'), TMPDIR=str(out/'tmp'))
    subprocess.run([*cmd, sys.executable, '-I', '-B', str(HERE), '--inside', str(out)], cwd=out,
                   env=env, check=True, timeout=1200)


def run(out):
    # Negative control uses a known existing TRAIN file, not dev. Fail closed if readable.
    try:
        with open('/data/train/tokens.bin', 'rb'):
            raise AssertionError('Landlock read guard inactive')
    except PermissionError:
        pass
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    sys.path.append('/task')
    from nanotb import score
    attempt = json.loads((RECIPE/'attempt.json').read_text())
    for name, digest in attempt['archive_members_sha256'].items():
        assert hashlib.sha256((RECIPE/name).read_bytes()).hexdigest() == digest, name
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    ckpt = out / 'checkpoint'
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1',
           f'--master-port={port}', '--nproc-per-node=2', str(RECIPE/'train.py'),
           '--data', str(out/'data'), '--out', str(ckpt), *FLAGS]
    with (out/'train.log').open('x') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=900)
    losses = [float(x) for x in re.findall(r'^step=\s*\d+ .*? loss=(\S+)', (out/'train.log').read_text(), re.M)]
    assert len(losses) == 6 and all(map(math.isfinite, losses))
    cfg = json.loads((ckpt/'config.json').read_text()); m = cfg['model']; s = cfg['train_summary']
    keys = ('layers', 'loop_num_passes', 'sliding_window_every_n', 'n_layers_per_attn_res_block',
            'd_rel', 'rel_extent', 'fourier_near', 'fourier_freqs', 'attn_sublayer_scale', 'mlp_sublayer_scale')
    assert tuple(m[k] for k in keys) == (16, 1, 4, 4, 16, 1024, 64, 32, 2.0, 0.5)
    clock = [json.loads(line) for line in (ckpt/'clock.jsonl').read_text().splitlines()]
    assert clock[0]['world_size'] == 2 and [r['step'] for r in clock if 'step' in r] == list(range(1,7))
    assert s['steps'] == 6 and s['total_tokens'] == 6144
    assert [(r['T'], r['B'], r['steps']) for r in s['stages']] == [(256,4,2),(512,2,4)]
    assert s['extra']['mode'] == 'dsir_uniform' and s['extra']['attached'] and s['extra_tokens'] > 0
    assert s['prim_tokens'] > 0 and s['n_sys_macros'] > 0
    state = torch.load(ckpt/'model.pt', map_location='cpu', weights_only=True)
    assert all(t.isfinite().all() for t in state.values())
    net = score.load_model(str(RECIPE), str(ckpt), torch.device('cpu')).model
    params = dict(net.named_parameters()); assert params and all(torch.equal(p, state[n]) for n,p in params.items())
    assert len(net.layers) == 16 and sum(not b.is_sliding for b in net.layers) == 4
    # Test the actual saved 16-layer child, not an independently initialized toy.
    assert [b.layer_idx for b in net.layers if b.is_block_boundary] == [0, 4, 8, 12]
    assert [b.layer_idx for b in net.layers if not b.is_sliding] == [3, 7, 11, 15]
    fresh = type(net)(m, skip_init=True).eval()
    keys_check = fresh.load_state_dict(state, strict=True, assign=True)
    assert not keys_check.missing_keys and not keys_check.unexpected_keys
    ids = torch.arange(1, 161); cu = torch.tensor([0, 113, 160], dtype=torch.int32)
    altered = ids.clone(); altered[76:113] += 17
    def logits(model, tokens):
        return model.lm_head(model.hidden(tokens, cu, 113))
    with torch.inference_mode():
        reference = logits(net, ids); reloaded = logits(fresh, ids); changed = logits(fresh, altered)
        reload_error = (reference - reloaded).abs().max().item()
        doc_error = (reloaded[113:] - changed[113:]).abs().max().item()
        prefix_error = (reloaded[:76] - changed[:76]).abs().max().item()
        assert reload_error == doc_error == prefix_error == 0 and (reloaded[76:113] != changed[76:113]).any()
    r = score.run(str(RECIPE), str(ckpt), str(out/'score_sessions.jsonl'), str(out/'score.json'),
                  gpus=0, max_window=128, causal=True, stateless=True, tta=False)
    checks = {k:r[k] for k in ('offsets_check','roundtrip_check','causal_check','stateless_check')}
    assert all(checks.values()) and r['causal']['checks'] and not r['stateless']['skipped']
    assert r['sessions'] == 2 and r['bytes_tool_args'] > 0 and math.isfinite(r['bpb_tool_args'])
    report = dict(candidate_archive_sha256=attempt['submission_sha256'], world_size=2, backend='gloo', model={k:m[k] for k in keys}, flags=FLAGS,
        fixture='Verified /data/train rows [0,24) primary; clips from [24,26) score; /data/train/extra/a [0,16) extra; all IDs distinct.',
        isolation='Landlock read allowlist (no /data); negative train-file control passed before train and score.',
        steps=s['steps'], prim_tokens=s['prim_tokens'], extra_tokens=s['extra_tokens'], stages=s['stages'],
        step_losses=losses, dsir_attach_step=s['extra']['attach_step'], dsir_selected=s['extra']['selected'],
        internal_val_docs=s['selection']['n_val_eval'], dual_surface=s['dual_surface'],
        system_macros=s['n_sys_macros'], ema=s['ema'], temp_cal=s['temp_cal'], cpu_train_wall_s=s['wall_s'],
        finite_checkpoint_tensors=len(state), reloaded_parameter_tensors=len(params),
        checkpoint_sha256=hashlib.sha256((ckpt/'model.pt').read_bytes()).hexdigest(),
        strict_reload_logit_max_abs=reload_error, packed_document_logit_max_abs=doc_error, causal_prefix_logit_max_abs=prefix_error,
        packed_check='Perturb positions 76:113 of document 1; require changed local logits, identical prefix and all logits of document 2 (113:160).',
        checks=checks, score_sessions=2, score_max_window=128, bytes_tool_args=r['bytes_tool_args'],
        fixture_bpb_tool_args=r['bpb_tool_args'], limitations='Reduced width, stages, context, vocabulary, corpus and step count. CPU projected dense reference only: no far offsets >=1024, CUDA/FA3/Triton, NCCL, compiled path, production memory/throughput or ranked dev quality. The tiny fixture has no internal validation docs: raw weights scored; EMA/Sphere-SWA/PEMA arm selection and temperature calibration not exercised. Scorer uses one CPU worker; no TTA.')
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    if sys.argv[1] == '--inside':
        run(Path(sys.argv[2]).resolve())
    else:
        launch(*(Path(p).resolve() for p in sys.argv[1:]))
