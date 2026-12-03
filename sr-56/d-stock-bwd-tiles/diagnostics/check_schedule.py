"""Run with python -IB check_schedule.py REPLAY {fit,group}. Train-only CPU diagnostic."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STOCK = 'f7cb5d7e12a8f30ccb6e15dbe93081d3c1dc31be4d3876e0beb8580fa36c25e5'
FIT = 'a0730ea79474b2668d52d403549f8ec48de8dbe0f0b6884265c551b9c7e10087'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fit_test(f, stock, new):
    items = f.windows('/data/train/sessions.jsonl.gz', 40, 9)
    rows, calls = [], []
    for mod in (stock, new):
        counts = Counter()
        backward = mod._BlockAttnRes.backward

        def observed(ctx, gout):
            counts[ctx.meta[3]] += 1  # real custom backward calls by N
            return backward(ctx, gout)

        # Both use fit_args' stock branch (never its v2/direct port). score() still uses eager.
        with patch.object(f.M, '_fused_block_attn_res', mod.block_attn_res), \
             patch.object(mod._BlockAttnRes, 'backward', staticmethod(observed)):
            print('BWD_TILES', mod.BWD_TILES, flush=True)
            rows.append(f.run('stock', 5657, items, 3))
        calls.append(counts)
        print('backward_counts_by_N', dict(counts), flush=True)
    assert calls[0] and calls[0] == calls[1]
    assert all(len(row) == 7 and all(map(math.isfinite, row)) for row in rows)
    delta = max(abs(a-b) for a, b in zip(*rows))
    print('max NLL or BPB delta', delta, flush=True)
    assert delta <= .005, 'paired training trajectories diverged'


def group_test(f, stock, new):
    t = f.torch
    t.manual_seed(5657)
    n, d, nb = 257, 96, 3  # full groups plus masked final tile, multiple D tiles
    for nq in (1, 3):
        states = [t.randn(n, d, dtype=t.bfloat16) for _ in range(nb+1)]
        query = t.randn((d,) if nq == 1 else (nq, 1, d))
        gout = t.randn(nq, n, d)
        assert query.count_nonzero() == query.numel()
        results = []
        with ExitStack() as stack:
            f.enable_interpreter_rne(stack)
            for mod in (stock, new):
                leaves = [x.detach().requires_grad_() for x in [*states, query]]
                out = mod.block_attn_res(leaves[:nb], leaves[nb], leaves[-1], 1e-6)
                out = out.unsqueeze(0) if nq == 1 else t.stack(out)
                grads = t.autograd.grad(out, leaves, gout)
                results.append([out.detach(), *grads])
        diffs = []
        for i, (a, b) in enumerate(zip(*results)):
            assert t.isfinite(a).all() and t.isfinite(b).all()
            err = (a.float() - b.float()).abs().max().item()
            diffs.append(err)
            if i < len(results[0])-1:
                assert t.equal(a, b), (i, err)
            else:
                assert a.norm() > 0 and b.norm() > 0
                t.testing.assert_close(a, b, atol=2e-5, rtol=2e-6)
                rel = ((a-b).norm()/a.norm()).item()
        print(json.dumps(dict(N=n, D=d, NB=nb, NQ=nq, groups=[math.ceil(n/(8*m.BWD_TILES)) for m in (stock,new)],
                              out_max=diffs[0], dblocks_max=diffs[1:nb+1], dpartial_max=diffs[-2],
                              dq_max=diffs[-1], dq_rel_l2=rel)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('replay', type=Path)
    p.add_argument('mode', choices=['fit', 'group'])
    args = p.parse_args()
    assert sys.flags.isolated and sys.dont_write_bytecode, 'requires python -IB'
    cache = HERE/'cache'
    cache.mkdir(exist_ok=True)
    os.environ.update(TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='', TMPDIR=str(cache), XDG_CACHE_HOME=str(cache),
                      TRITON_CACHE_DIR=str(cache/'triton'), TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'))
    root = args.replay.resolve()
    diag = root/'diagnostics/fit_args.py'
    source = root/'job/inkling_attnres.py'
    old = source.read_bytes()
    assert hashlib.sha256(old).hexdigest() == STOCK and hashlib.sha256(diag.read_bytes()).hexdigest() == FIT
    f = load('fit_args', diag)
    stock = sys.modules['inkling_attnres']
    new = load('bwd4_attnres', source)
    new.BWD_TILES = 4  # same runtime setting as the submitted trainer
    assert Path(stock.__file__).resolve() == source and f.M._fused_block_attn_res is stock.block_attn_res
    assert (stock.BWD_TILES, new.BWD_TILES) == (16, 4)
    f.torch.set_num_threads(1)
    (fit_test if args.mode == 'fit' else group_test)(f, stock, new)


if __name__ == '__main__':
    main()
