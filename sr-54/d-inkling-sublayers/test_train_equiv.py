"""Standalone CPU equal-step gate: python -IB test_train_equiv.py

Uses only synthetic windows, stock eager ChunkedCE, Inkling2Mini and MuonH.
Compares every post-update state_dict with stock, not just the final loss.
TRITON_INTERPRET is not needed: this tests the CPU path, not SM90 execution.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path
import sys


def single_cpu():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for var in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                "GOTO_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS",
                "TBB_NUM_THREADS", "TORCH_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS", "RAYON_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


STAGES = ("slide_pre", "full_pre", "attn_post", "mlp_post")
CASES = ("off", *STAGES, "all", "recompute")


def run_arm(torch, patch_mod, args, passes, case):
    # Fresh globals for each arm: patch(M) is intentionally not reversible.
    M = load_mod("model", args.model_dir / "model.py")
    T = load_mod("stock_train", args.model_dir / "train.py")
    if case != "stock":
        flags = {stage: case in (stage, "all", "recompute") for stage in STAGES}
        original = {s: getattr(M, "_" + s.upper()) for s in STAGES}
        patch_mod.patch(M, **flags, recompute_gu=(case == "recompute"))
        for s in STAGES:
            assert (getattr(M, "_" + s.upper()) is not original[s]) == flags[s], s

    cfg = dict(M.CONFIG, vocab=513, hidden=64, inter=96, layers=6, loop_start=2,
               loop_end=4, loop_num_passes=passes, n_layers_per_attn_res_block=2,
               heads=4, kv_heads=2, head_dim=16, d_rel=8, qk_l2_clip_threshold=8.0,
               loop_gate_rank=8, seq_len=32, sliding_window_size=16, rel_extent=16,
               log_scaling_n_floor=8)
    torch.manual_seed(0)
    model = M.Inkling2Mini(cfg)
    model.init_weights(0)
    opt = T.MuonH(model)
    gW = torch.empty_like(model.lm_head.weight, dtype=torch.bfloat16)
    rng = torch.Generator().manual_seed(56)
    for step in range(args.steps):
        ids = torch.randint(1, cfg['vocab'], (2, cfg['seq_len']), generator=rng)
        ids[0, 3 + step % 10] = 0  # synthetic EOS; includes an internal short document
        cu, mx = M.doc_boundaries(torch.where(ids == 0, M.EOS_ID, ids))
        weights = torch.rand(ids.shape, generator=rng) + 0.2
        weights[torch.rand(ids.shape, generator=rng) < 0.35] = 0
        weights[:, -1] = 0
        flat = ids.flatten()
        model.zero_grad(set_to_none=True)
        h = model.hidden(flat, cu, mx)
        loss = T.ChunkedCE.apply(h, model.lm_head.weight, flat.roll(-1), weights.flatten(), 17, gW)
        loss.backward()
        model.lm_head.weight.grad = gW.float()
        # Stock MuonH foreach groups require dense grads. Only cross-pass gates and
        # message queries are disconnected on loop1; never hide missing active grads.
        for name, param in model.named_parameters():
            if param.grad is None:
                assert passes == 1 and (name == 'message_queries' or '_msg_gate.' in name), name
                param.grad = torch.zeros_like(param)
        opt.step(0.01, 0.004)
        yield loss.item(), model.state_dict()


def check(torch, args, patch_mod):
    all_ok = True
    for passes in (1, 3):
        ref = [(loss, {k: v.clone() for k, v in sd.items()})
               for loss, sd in run_arm(torch, patch_mod, args, passes, 'stock')]
        for case in CASES:
            first_bad = None
            worst_loss = worst_param = 0.0
            worst_key = '-'
            different = set()
            for step, ((loss, sd), (ref_loss, ref_sd)) in enumerate(zip(
                    run_arm(torch, patch_mod, args, passes, case), ref, strict=True), 1):
                assert sd.keys() == ref_sd.keys()
                rel = abs(loss - ref_loss) / max(abs(ref_loss), 1e-12)
                worst_loss = max(worst_loss, rel if math.isfinite(rel) else math.inf)
                for k, expected in ref_sd.items():
                    actual = sd[k]
                    assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype), k
                    if not torch.equal(actual, expected):
                        different.add(k)
                        err = (actual - expected).abs().max().item()
                        if not math.isfinite(err):
                            err = math.inf
                        if err > worst_param:
                            worst_param, worst_key = err, k
                if first_bad is None and (different or worst_loss > 1e-7):
                    first_bad = step
            ok = first_bad is None
            all_ok &= ok
            print(f"loop{passes} {case:10} {'PASS' if ok else 'FAIL'} first_bad={first_bad} "
                  f"diff_tensors={len(different)}/{len(ref_sd)} max_param={worst_param:.3g} "
                  f"({worst_key}) max_loss_rel={worst_loss:.3g}", flush=True)
    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, default=Path('/opt/start/arch/inkling_2_mini'))
    ap.add_argument('--steps', type=int, default=6)
    args = ap.parse_args()
    if args.steps < 2:
        ap.error('--steps must be >= 2 for a trajectory comparison')
    if os.environ.get('TRITON_INTERPRET') == '1':
        ap.error('this gate covers eager CPU; unset TRITON_INTERPRET')
    single_cpu()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    patch_mod = load_mod('inkling_sublayers', Path(__file__).with_name('inkling_sublayers.py'))
    print(f"CPU {os.sched_getaffinity(0)}, torch threads=1/1, {args.steps} synthetic steps per arm", flush=True)
    return 0 if check(torch, args, patch_mod) else 1


if __name__ == '__main__':
    sys.exit(main())
