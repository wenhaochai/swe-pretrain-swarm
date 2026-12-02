"""Verify static _M lm_head cast caching: byte-exact logits/bits, mutation invalidation, and BF16 V32768x512 head pass."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

HERE = Path(__file__).resolve().parent
RECIPE_REL = 'sr-53/macro-static-trunk/recipe'
CAND_RECIPE = HERE.parents[1] / RECIPE_REL
sys.path.insert(0, '/task')
from nanotb.bpb import causal_check, stateless_probe_check, stateless_probe_init, token_bits


def load_mod(name, path):
    sdir = str(path.parent)
    added = sdir not in sys.path
    if added:
        sys.path.insert(0, sdir)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added:
            sys.path.remove(sdir)


def timed(fn):
    w0, c0 = time.perf_counter_ns(), time.process_time_ns()
    out = fn()
    return out, [(time.perf_counter_ns() - w0) / 1e6, (time.process_time_ns() - c0) / 1e6]


def alloc_bytes(fn):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    return sum(max(0, int(e.self_cpu_memory_usage)) for e in prof.key_averages())


def main(tmp: Path):
    torch.set_num_threads(1)
    parent_dir = tmp / 'parent_recipe'
    parent_dir.mkdir()
    ref = 'b16c18d1:' + RECIPE_REL
    names = subprocess.check_output(['git', '-C', str(HERE), 'ls-tree', '--full-tree', '--name-only', ref], text=True).splitlines()
    assert len(names) == 6 and all('/' not in n and n.endswith('.py') for n in names)
    for name in names:
        (parent_dir / name).write_bytes(subprocess.check_output(['git', '-C', str(HERE), 'show', f'{ref}/{name}']))

    sys.path.insert(0, str(CAND_RECIPE))
    import train as T

    src, off = T.load_source_tokens('/data/train')
    dec = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    held = set(np.random.default_rng((0, 9911)).choice(len(off), min(128, len(off) // 8), replace=False))
    tok = T.fit_copy_tokenizer(src, off, dec, 1024, 24, 0, exclude_src_set=held, slice_toks=256, max_mb=4)
    ckpt = tmp / 'ckpt'
    ckpt.mkdir()
    tok.save(str(ckpt / 'custom_tok.json'))

    pmod = load_mod('parent_model_hcast', parent_dir / 'model.py')
    cmod = load_mod('cand_model_hcast', CAND_RECIPE / 'model.py')

    cfg_model = dict(
        cmod.CONFIG,
        vocab=tok.vocab_size,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        eot_id=int(tok.token_to_id('<|eot_id|>')),
        layers=2,
        hidden=64,
        mlp_dim=128,
        heads=2,
        kv_heads=2,
        gate_groups=2,
        head_dim=32,
        rope_dim=16,
        seq_len=512,
        short_window=256,
        window_schedule=None,
    )
    model = cmod.MHGAU(cfg_model).eval()
    model.reset_parameters(9760)
    torch.save(model.state_dict(), ckpt / 'model.pt')
    (ckpt / 'config.json').write_text(json.dumps({'model': cfg_model}))

    M0 = pmod.load(str(ckpt), 'cpu')
    M1 = cmod.load(str(ckpt), 'cpu')

    with gzip.open('/data/train/sessions.jsonl.gz', 'rt', encoding='utf-8') as f:
        texts = [json.loads(next(f))['text'] for _ in range(3)]
    crops = [M0.tokenize(s)[:769] for s in texts]
    assert all(len(c) == 769 for c in crops)

    # 1. Exact FP32 & BF16-test full-scorer checks + causal + stateless + weight-mutation refresh
    full_stats = {}
    for bf in (False, True):
        os.environ['NANOTB_CPU_BF16_TEST'] = str(int(bf))
        mode = 'bf16' if bf else 'fp32'
        for shape in ((1, 289), (2, 512), (9, 457)):
            x = torch.tensor(crops[0][:shape[1]], dtype=torch.long).repeat(shape[0], 1)
            y0, y1 = M0.logits(x), M1.logits(x)
            assert y0.dtype == y1.dtype == torch.float32 and y0.shape == y1.shape
            assert torch.equal(y0.view(torch.uint8), y1.view(torch.uint8))

        p0 = stateless_probe_init(M0, crops[0], 'cpu', max_window=512)
        p1 = stateless_probe_init(M1, crops[0], 'cpu', max_window=512)
        pairs = []
        for k in range(6):
            row = [None, None]
            outs = [None, None]
            for j in (k % 2, 1 - k % 2):
                m = (M0, M1)[j]
                outs[j], row[j] = timed(lambda mm=m: np.concatenate([token_bits(mm, c, 'cpu', max_window=512) for c in crops]))
            assert outs[0].tobytes() == outs[1].tobytes()
            pairs.append(row)
        s0 = stateless_probe_check(M0, p0, 'cpu')
        s1 = stateless_probe_check(M1, p1, 'cpu')
        c0 = causal_check(M0, crops[0], 'cpu', seed=77, max_window=512)
        c1 = causal_check(M1, crops[0], 'cpu', seed=77, max_window=512)
        assert s0['ok'] and s1['ok'] and s0['max_diff'] == 0.0 and s1['max_diff'] == 0.0
        assert c0['ok'] and c1['ok'] and c0['max_diff'] == 0.0 and c1['max_diff'] == 0.0
        alloc = [alloc_bytes(lambda mm=m: token_bits(mm, crops[0], 'cpu', max_window=512)) for m in (M0, M1)]
        full_stats[mode] = dict(alloc_bytes=alloc, times_ms=pairs)

    # Verify automatic invalidation on in-place weight update and parameter replacement
    os.environ['NANOTB_CPU_BF16_TEST'] = '1'
    x_mut = torch.tensor(crops[0][:64], dtype=torch.long)[None]
    _ = M0.logits(x_mut), M1.logits(x_mut)
    with torch.no_grad():
        M0.model.lm_head.weight.add_(0.125)
        M1.model.lm_head.weight.add_(0.125)
    ym0, ym1 = M0.logits(x_mut), M1.logits(x_mut)
    assert torch.equal(ym0.view(torch.uint8), ym1.view(torch.uint8))
    new_w = torch.nn.Parameter(M0.model.lm_head.weight.detach().clone() * -0.5)
    M0.model.lm_head.weight = new_w
    M1.model.lm_head.weight = torch.nn.Parameter(new_w.detach().clone())
    yr0, yr1 = M0.logits(x_mut), M1.logits(x_mut)
    assert torch.equal(yr0.view(torch.uint8), yr1.view(torch.uint8))

    # 2. Production-head-geometry (V=32768, D=512, 8 windows x T=128) isolated cast+projection replay
    V_prod, D_prod, T_win, n_win = 32768, 512, 128, 8
    g = torch.Generator(device='cpu').manual_seed(9761)
    W_fp32 = torch.nn.Parameter(torch.randn((V_prod, D_prod), generator=g, dtype=torch.float32) * (D_prod ** -0.5))
    hs = [torch.randn((T_win, D_prod), generator=g, dtype=torch.bfloat16) for _ in range(n_win)]

    def ref_head_windows():
        acc = 0.0
        for h in hs:
            W = W_fp32.to(h.dtype)
            out = (h @ W.t()).float()
            acc += float(out[0, 0].item())
        return acc

    cache = {'w': None, 'k': None}
    def cand_head_windows():
        acc = 0.0
        for h in hs:
            w_key = (W_fp32._version, W_fp32.data_ptr(), W_fp32.device, h.dtype)
            if cache['w'] is None or cache['k'] != w_key:
                cache['w'] = W_fp32.detach().to(h.dtype)
                cache['k'] = w_key
            W = cache['w']
            out = (h @ W.t()).float()
            acc += float(out[0, 0].item())
        return acc

    # Prime cand cache once (simulating post-window-1 steady state across windows 2..K) vs fresh-instance 8-window pass
    cache['w'] = None; cache['k'] = None
    a_fresh = [alloc_bytes(ref_head_windows), alloc_bytes(cand_head_windows)]
    a_warm = [alloc_bytes(ref_head_windows), alloc_bytes(cand_head_windows)]

    prod_fresh_ms = []
    prod_warm_ms = []
    for k in range(6):
        row_f = [None, None]
        for j in (k % 2, 1 - k % 2):
            if j == 1:
                cache['w'] = None; cache['k'] = None
            val, row_f[j] = timed((ref_head_windows, cand_head_windows)[j])
            if j == 0:
                v0 = val
            else:
                v1 = val
        assert v0 == v1
        prod_fresh_ms.append(row_f)

        cache['w'] = W_fp32.detach().to(torch.bfloat16)
        cache['k'] = (W_fp32._version, W_fp32.data_ptr(), W_fp32.device, torch.bfloat16)
        row_w = [None, None]
        for j in (k % 2, 1 - k % 2):
            val, row_w[j] = timed((ref_head_windows, cand_head_windows)[j])
        prod_warm_ms.append(row_w)

    print(json.dumps(dict(
        full_d64_v1024=full_stats,
        prod_head_v32768_d512_8win=dict(
            fresh_alloc_bytes=a_fresh,
            warm_alloc_bytes=a_warm,
            fresh_ms=prod_fresh_ms,
            warm_ms=prod_warm_ms,
        ),
    )), flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
