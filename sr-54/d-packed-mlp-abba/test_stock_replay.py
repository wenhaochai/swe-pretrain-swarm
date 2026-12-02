"""Replay the positive smoke's actual mixed trainer trajectory using stock throughout.

First run smoke_test.py --keep. Then run this script with its artifact root.
Compares losses after every step and the entire final checkpoint; never times arms.
"""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile

SELF = Path(__file__).resolve()
sys.path.insert(0, str(SELF.parent))
import smoke_test as smoke


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def worker(root, out):
    smoke.setup_model()
    import train
    # Only intervention: wherever the trainer would install B, return stock A.
    # Still use the real preflight, loader, optimizer, reductions and step limit.
    train.packed_stage = lambda stock, do_compile: stock
    sys.argv = [str(smoke.JOB / 'train.py'), '--data', str(root / 'data'), '--out', str(out),
                '--seq_len', str(smoke.CFG['seq_len']), '--steps', str(smoke.STEPS),
                '--max_steps', str(smoke.STEPS), '--batch', '2', '--seed', '54',
                '--ce_chunk', '17', '--compile', '0', '--ar_ab', '1', '--warmup_cycles', '1']
    train.main()


def check(root, out):
    import torch
    source = root / 'out'
    for p in (source, out):
        gate = json.loads((p / 'preflight.json').read_text())
        assert gate['passed'] and gate['gradients_checked'] == 159
    assert (source / 'tokenizer.json').read_bytes() == (out / 'tokenizer.json').read_bytes()
    a, b = [rows(p / 'train_log.jsonl') for p in (source, out)]
    assert len(a) == len(b) == 12
    for x, y in zip(a, b, strict=True):
        for k in ('step', 'phase', 'arm', 'lr_factor', 'loss'):
            assert x[k] == y[k], (k, x, y)
    states = [torch.load(p / 'model.pt', map_location='cpu', weights_only=True) for p in (source, out)]
    m, s = states
    assert m.keys() == s.keys()
    bad = [k for k in m if not torch.equal(m[k], s[k]) or not torch.isfinite(s[k]).all().item()]
    assert not bad, bad
    print(f'PASS: 12 matching step losses, all {len(m)} saved tensors identical to all-stock replay.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, help='positive smoke artifact root')
    ap.add_argument('--worker-out', type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('run without -O')
    root = args.root.resolve()
    smoke.pin_cpus(args.worker_out is not None)
    if args.worker_out is None:
        out = Path(tempfile.mkdtemp(prefix='packed-stock-replay-', dir='/tmp'))
        print(f'Stock replay: {out}', flush=True)
        cmd = [sys.executable, '-IB', '-m', 'torch.distributed.run', '--nnodes=1',
               '--nproc-per-node=2', '--rdzv-backend=c10d', '--rdzv-endpoint=127.0.0.1:0',
               '--local-addr=127.0.0.1', '--no-python', sys.executable, '-IB', str(SELF),
               str(root), '--worker-out', str(out)]
        subprocess.run(cmd, check=True, timeout=600)
        check(root, out)
    else:
        worker(root, args.worker_out)
