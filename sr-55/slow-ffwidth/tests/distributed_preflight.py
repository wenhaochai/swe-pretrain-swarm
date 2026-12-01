#!/usr/bin/env python3
"""Two CPU train steps, then check the saved model in a new process. Run with python -I -B."""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

# Keep all three hourglass stages and default auxiliary losses / pointer training.
FLAGS = '''--seed 55 --max_steps 2 --batch 2 --seq_len 64 --hidden 32
--heads 4 --kv_heads 4 --head_dim 64 --rope_dim 32 --gate_groups 2
--short_window 32 --window_schedule 16,32,32,-1 --target_vocab 1024
--tok_fit_docs 8 --tok_fit_slice_toks 512 --tok_fit_max_mb 4
--stratify_shards 1 --compile 0 --smem_ce 0 --prog_3stage 0
--dyn_holdout_docs 0 --dyn_eval 0 --ce_chunk 64 --warmup_steps 1 --log_every 1'''.split()


def make_slice(root):
    import numpy as np
    src = Path('/data/train')
    dst = root / 'train'
    dst.mkdir(parents=True)
    offsets = np.load(src / 'offsets.npy', mmap_mode='r', allow_pickle=False)[:8]
    assert len(offsets) == 8 and offsets[0, 0] == 0 and (offsets[1:, 0] == offsets[:-1, 1]).all()
    n = int(offsets[-1, 1])
    assert 0 < n < 1000000
    tokens = np.memmap(src / 'tokens.bin', dtype=np.uint32, mode='r', shape=(n,))
    tokens.tofile(dst / 'tokens.bin')
    np.save(dst / 'offsets.npy', offsets, allow_pickle=False)
    with gzip.open(src / 'sessions.jsonl.gz', 'rb') as f, gzip.open(dst / 'sessions.jsonl.gz', 'wb') as out:
        for _ in offsets:
            line = next(f)
            assert line.endswith(b'\n')
            out.write(line)
    (root / 'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json')
    print(f'slice: first {len(offsets)} complete /data/train sessions, {n} source IDs', flush=True)


def check(candidate, out, profile):
    import torch
    sys.path[:0] = [str(candidate), '/task']
    import model
    cfg = json.loads((out / 'config.json').read_text())
    stats = cfg['train_summary']
    assert not torch.cuda.is_available() and stats['steps'] == 2 and stats['total_tokens'] == 256
    runner = model.load(str(out), torch.device('cpu'))
    text = '<tool_response>alpha</tool_response><tool_call>{"arguments":{"x":"alpha"}}</tool_call>'
    ids = torch.tensor([runner.tokenize(text)])
    assert 1 < ids.shape[1] <= 64
    seen = []
    hooks = []
    if profile != 'tiny':
        # Inspect the CLI parser without constructing a production-width model.
        import train
        sys.argv = [str(candidate/'train.py'), '--data', 'unused', '--out', 'unused']
        d = train.parse()
        print('production defaults:', {k: getattr(d,k) for k in ('layers','hidden','mlp_dim','seq_len','batch','target_train_wall','max_steps')})
        assert d.layers == cfg['model']['layers'] == 20 and d.target_train_wall == 6400 and d.max_steps == 0
        assert cfg['model']['mlp_dim'] == 64 and all(b.w_down is not None for b in runner.model.layers)
        for i, layer in enumerate(runner.model.layers):
            hooks.append(layer.register_forward_pre_hook(lambda _, a, i=i: seen.append((i, len(a[0])))))
    with torch.inference_mode():
        scores = runner.logits(ids)
    for hook in hooks:
        hook.remove()
    if profile != 'tiny':
        t = ids.shape[1]
        middle = t if profile == 'stride1' else (t+3)//4
        assert seen == list(enumerate([t]*5 + [middle]*10 + [t]*5)), seen
        print('observed (layer, input tokens):', seen)
    assert scores.shape == (*ids.shape, cfg['model']['vocab']) and scores.device.type == 'cpu'
    assert scores.isfinite().all() and scores.std(dim=-1).gt(0).all()
    # Raw source IDs and checkpoint BPE IDs have different vocabularies.
    # Decode a contiguous real training prefix, then use the loaded wrapper to encode it.
    import numpy as np
    import train
    data = out.parent / 'data'
    tokens = np.fromfile(data/'train'/'tokens.bin', dtype=np.uint32, count=128)
    source = train.SourceDecoder(str(data/'tokenizer.json'))
    prefix, _, _ = source.decode_body(tokens, 0, len(tokens))
    real = torch.tensor([runner.tokenize(prefix)[:64]])
    assert real.shape == (1, 64)
    with torch.inference_mode():
        actual = runner.logits(real)
    assert actual.shape == (*real.shape, cfg['model']['vocab']) and actual.device.type == 'cpu'
    assert actual.isfinite().all() and actual.std(dim=-1).gt(0).all()
    print(f'train-prefix reload: finite CPU logits {tuple(actual.shape)}')
    print(f'PASS: saved steps={stats["steps"]} tokens={stats["total_tokens"]}; fresh model.load; finite CPU logits {tuple(scores.shape)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path, help='reviewed sr55/sr69-style source directory with train.py and model.py')
    parser.add_argument('--hybrid20', action='store_true', help='preserve and check default 20-layer 5/10/5 stride-four routing and 6400s wall target')
    parser.add_argument('--stride1', action='store_true', help='expect a full-rate middle tower with --hybrid20')
    args = parser.parse_args()
    if args.stride1 and not args.hybrid20:
        parser.error('--stride1 requires --hybrid20')
    candidate = args.candidate.resolve(strict=True)
    if not (candidate / 'train.py').is_file():
        parser.error('candidate must contain train.py')
    if not sys.flags.isolated or sys.flags.optimize:
        parser.error('use python -I -B without optimization')
    os.umask(0o077)
    run = Path(tempfile.mkdtemp(prefix='sr55-preflight-run-', dir='/workspace'))
    print('run:', run, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0',
               NANOTB_ROOT='/task', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1',
               HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', TMPDIR=str(run), TRITON_CACHE_DIR=str(run/'triton'),
               TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'), TORCH_EXTENSIONS_DIR=str(run/'extensions'))
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'NANOTB_OUT', 'NANOTB_TRAIN_SECONDS', 'NANOTB_MODE'):
        env.pop(key, None)
    py = [sys.executable, '-I', '-B', '-u']
    with tempfile.TemporaryDirectory(dir=run, prefix='payload-') as tmp:
        data, out = Path(tmp)/'data', Path(tmp)/'out'
        make_slice(data)
        for name in ('torch', 'numpy', 'tokenizers', 'tiktoken', 'triton', 'pyarrow', 'kernels', 'flash-attn'):
            try:
                print(name, importlib.metadata.version(name))
            except importlib.metadata.PackageNotFoundError:
                print(name, 'not installed')
        base = py + [str(candidate/'train.py')]
        help_text = subprocess.check_output(base + ['--help'], env=env, cwd="/workspace", text=True, timeout=120)
        (run/'help.txt').write_text(help_text)
        profile = 'stride1' if args.stride1 else 'hybrid20' if args.hybrid20 else 'tiny'
        shape = [] if args.hybrid20 else ['--layers', '4']
        if '--mlp_dim' in help_text:
            shape += ['--mlp_dim', '64']
        flags = FLAGS + shape + ['--data', str(data), '--out', str(out)]
        for flag in flags[::2]:
            if not re.search(r'(?<!\w)' + re.escape(flag) + r'(?!\w)', help_text):
                raise RuntimeError(f'unsupported smoke flag {flag}; adapt driver')
        digest = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(candidate.glob('*.py'))}
        (run/'invocation.json').write_text(json.dumps(dict(candidate=str(candidate), flags=flags, source_sha256=digest), indent=2))
        distributed = py + ['-m', 'torch.distributed.run', '--rdzv-backend=static', '--master-addr=127.0.0.1', '--master-port=29477', '--nproc_per_node=2', '--no-python'] + base
        for name, cmd in [('train', distributed + flags), ('load', py + [str(Path(__file__).resolve()), '_check', str(candidate), str(out), profile])]:
            print(shlex.join(cmd), flush=True)
            log = run / (name+'.log')
            with log.open('w') as f:
                result = subprocess.run(cmd, env=env, cwd="/workspace", stdout=f, stderr=subprocess.STDOUT, timeout=300)
            print(log.read_text()[-4500:], flush=True)
            result.check_returncode()
        train = (run/'train.log').read_text()
        rows = re.findall(r'^step=\s*(\d+) .*? loss=(\S+)', train, re.M)
        import math
        assert [int(i) for i, _ in rows] == [1, 2] and all(math.isfinite(float(v)) for _, v in rows)
    print('Slice and checkpoint removed; logs retained:', run)


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == '_check':
        check(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        main()
