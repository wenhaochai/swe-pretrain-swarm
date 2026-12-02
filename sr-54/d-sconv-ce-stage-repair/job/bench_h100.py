"""Per-GPU SM90 H100 equivalence, peak-VRAM, profiler, and 4-arm factorial ABBA suite (`sr-54/d-inkling-sconv-ce-h100`).

Invoked across all 8 GPUs in parallel after distributed training (`--section <name> --out <json>`).
Supports `BENCH_DRY=1` on CPU so local preflight executes every section end-to-end before queueing on 8xH100.
"""
import argparse
import gc
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import model as M  # noqa: E402
import inkling_attnres  # noqa: E402
import inkling_sconv  # noqa: E402
import inkling_ckpt  # noqa: E402
import inkling_attn_fused  # noqa: E402
import inkling_static_sconv  # noqa: E402
import inkling_inplace_ce  # noqa: E402
from train import ChunkedCE, MuonH, _ce_chunk  # noqa: E402
import train as TR  # noqa: E402

DRY = (os.environ.get("BENCH_DRY") == "1") or (not torch.cuda.is_available())
DEV = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
if DEV.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

STOCK_BLOCK_AR = M._BLOCK_AR
STOCK_ATTN = M._InklingTritonAttn
STOCK_STATIC_SCONV = M.static_sconv
STOCK_DYN_SCONV = M.dynamic_sconv
STOCK_CKPT = M.grad_ckpt


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def clean_mem():
    gc.collect()
    if DEV.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def mem_alloc_gb():
    return (torch.cuda.memory_allocated() / (1024 ** 3)) if DEV.type == "cuda" else 0.0


def max_mem_gb():
    return (torch.cuda.max_memory_allocated() / (1024 ** 3)) if DEV.type == "cuda" else 0.0


def time_fn(fn, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    sync()
    if DEV.type == "cuda":
        evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for s, e in evs:
            s.record()
            fn()
            e.record()
        sync()
        return [s.elapsed_time(e) for s, e in evs]
    dts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dts.append((time.perf_counter() - t0) * 1e3)
    return dts


def max_rel(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> float:
    af, bf = a.detach().float(), b.detach().float()
    denom = torch.maximum(bf.abs().amax(), torch.tensor(eps, device=bf.device))
    return float(((af - bf).abs().amax() / denom).item())


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().flatten(), b.detach().double().flatten()
    na, nb = torch.linalg.vector_norm(af), torch.linalg.vector_norm(bf)
    if float(na) == 0.0 and float(nb) == 0.0:
        return 1.0
    return float((torch.dot(af, bf) / (na * nb).clamp(min=1e-30)).item())


# Larger than every finite bf16 distance; never passes a finite-ULP threshold.
NONFINITE_ULP = 65536


def bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape and a.device == b.device
    if not a.numel():
        return 0
    # All callers compare matrices. Slice before flattening so strided inputs do
    # not require a full contiguous copy. Treat the two encodings of zero alike.
    assert a.ndim == 2
    def ordinal(x):
        i = x.contiguous().view(torch.int16).int()
        return torch.where(i < 0, -32768 - i, i)
    worst = torch.zeros((), device=a.device, dtype=torch.int32)
    cols = min(a.size(1), 1 << 20)
    rows = max(1, (1 << 20) // cols)
    for r in range(0, a.size(0), rows):
        for c in range(0, a.size(1), cols):
            x = ordinal(a[r:r+rows, c:c+cols])
            y = ordinal(b[r:r+rows, c:c+cols])
            bad = (x.abs() >= 0x7f80) | (y.abs() >= 0x7f80)
            worst = torch.maximum(worst, torch.where(bad, NONFINITE_ULP, (x-y).abs()).amax())
    return int(worst.item())


def ce_reference(logits, tgt, w, inv_n, rows=32):
    # Diagnostic reference only. Keep the final loss reduction over all rows.
    grad = torch.empty_like(logits)
    losses = torch.empty_like(w)
    for start in range(0, len(w), rows):
        s = slice(start, start + rows)
        lf = logits[s].float()
        lse = torch.logsumexp(lf, -1)
        target = tgt[s, None]
        prob = torch.exp(lf - lse[:, None])
        prob.scatter_(1, target, prob.gather(1, target) - 1.)
        grad[s] = prob * (w[s] * inv_n)[:, None]
        losses[s] = (lse - lf.gather(1, target).squeeze(1)) * w[s]
    return grad, losses.sum()


def make_cu_seqlens(N: int, n_docs: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    if n_docs <= 1 or N < n_docs * 4:
        return torch.tensor([0, N], device=DEV, dtype=torch.int32)
    cuts = sorted(rng.choice(np.arange(2, N - 1), size=n_docs - 1, replace=False).tolist())
    return torch.tensor([0, *cuts, N], device=DEV, dtype=torch.int32)


def _bind_fn(fn, globs, suffix):
    # Dynamo caches by code identity; each private globals dict needs its own code.
    return types.FunctionType(fn.__code__.replace(), globs, f"{fn.__name__}_{suffix}", fn.__defaults__, fn.__closure__)


def static_sconv_jitter(x, w3, same1, same2, same3):
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    out_f = (y + xf) * (5.0 ** -0.5)
    # Deterministic, checkpoint-replay-exact 1e-6 relative perturbation.
    out_f = out_f * (1.0 + 1e-6 * torch.sin(out_f * 12345.6789))
    return out_f.to(x.dtype)


def build_stages(sconv_fn, suffix: str, do_compile: bool):
    globs = dict(M.__dict__, static_sconv=sconv_fn)
    fns = (
        _bind_fn(M._sliding_attn_pre, globs, suffix),
        _bind_fn(M._attn_out_and_sconv, globs, suffix),
        _bind_fn(M._mlp_and_sconv, globs, suffix),
    )
    if do_compile and DEV.type == "cuda":
        return tuple(torch.compile(f) for f in fns)
    return fns


def configure_trunk(mode: str, do_compile: bool):
    """mode in {'stock', 'd3', 'd4'}."""
    M.static_sconv = STOCK_STATIC_SCONV
    if mode == "stock":
        M._BLOCK_AR = STOCK_BLOCK_AR
        M.dynamic_sconv = STOCK_DYN_SCONV
        M.grad_ckpt = STOCK_CKPT
        M._InklingTritonAttn = STOCK_ATTN
    elif mode in ("d3", "d4"):
        inkling_sconv.patch(M)
        inkling_ckpt.patch(M)
        if DEV.type == "cuda":
            M._BLOCK_AR = inkling_attnres.block_attn_res
            M._InklingTritonAttn = inkling_attn_fused.InklingAttnFused if mode == "d4" else STOCK_ATTN
        else:
            M._BLOCK_AR = STOCK_BLOCK_AR
            M._InklingTritonAttn = STOCK_ATTN
    else:
        raise ValueError(mode)
    if do_compile and DEV.type == "cuda":
        M._FULL_PRE = torch.compile(M._full_attn_pre)
        M._MSG_GATE = torch.compile(M._msg_gate_fn)
    else:
        M._FULL_PRE = M._full_attn_pre
        M._MSG_GATE = M._msg_gate_fn


def make_model_cfg(kind: str, vocab: int, seq_len: int):
    if DRY:
        return dict(
            M.CONFIG,
            vocab=512, seq_len=seq_len, layers=6, loop_start=2, loop_end=4, loop_num_passes=2,
            n_layers_per_attn_res_block=2, hidden=64, heads=4, kv_heads=2, head_dim=16,
            inter=128, d_rel=8, rel_extent=64, sliding_window_size=64, loop_gate_rank=8,
        )
    if kind == "D512":
        return dict(M.CONFIG, vocab=vocab, seq_len=seq_len)
    if kind == "D1024":
        return dict(
            M.CONFIG,
            vocab=vocab, seq_len=seq_len,
            hidden=1024, heads=16, kv_heads=4, head_dim=64,
            inter=3072, loop_gate_rank=32,
        )
    raise ValueError(kind)


def prof_lines(tag: str, fn, row_limit: int = 12):
    if DRY or DEV.type != "cuda":
        fn()
        return [f"[profile] {tag}: skipped on CPU/DRY"]
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts) as prof:
        fn()
        sync()
    tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=row_limit, max_name_column_width=64)
    out = []
    for ln in tbl.splitlines():
        s = ln.strip()
        if s and not s.startswith("---"):
            out.append(f"[profile] {tag}: {s}")
    return out


# --------------------------------------------------------------------------------------------- GPU 0: equiv_sconv
def section_equiv_sconv():
    summary = []
    details = {"op_cases": [], "train_cases": []}
    N = 128 if DRY else 65536
    chans = (32, 64) if DRY else (256, 512, 1024, 2048)
    cu = make_cu_seqlens(N, 5 if DRY else 17, seed=7)
    doc_start, _, _, same1, same2, same3 = M.build_doc_meta(cu, N, 8192, 1.0)

    worst_bf16_ulp = 0
    worst_bf16_dx = 0.0
    worst_bf16_dw = 0.0
    worst_fp32_rel = 0.0
    exact_ds_all = True

    for dt_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        for C in chans:
            g = torch.Generator(device=DEV).manual_seed(100 + C + (0 if dt == torch.bfloat16 else 1))
            x0 = torch.randn((N, C), device=DEV, dtype=dt, generator=g)
            w0 = (torch.randn((4, 1, C), device=DEV, dtype=torch.float32, generator=g) * 0.15)
            gy = torch.randn((N, C), device=DEV, dtype=dt, generator=g)

            xr, wr = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
            yr = STOCK_STATIC_SCONV(xr, wr, same1, same2, same3)
            yr.backward(gy)

            xs, ws = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
            ys = inkling_static_sconv.static_sconv(xs, ws, same1, same2, same3)
            ys.backward(gy)

            xd, wd = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
            yd = inkling_static_sconv.static_sconv_triton(xd, wd, doc_start)
            yd.backward(gy)

            ds_eq = bool(torch.equal(ys, yd) and torch.equal(xs.grad, xd.grad) and torch.equal(ws.grad, wd.grad))
            exact_ds_all = exact_ds_all and ds_eq
            y_rel = max_rel(ys, yr)
            dx_rel = max_rel(xs.grad, xr.grad)
            dw_rel = max_rel(ws.grad, wr.grad)
            ulp = bf16_max_ulp(ys, yr) if dt == torch.bfloat16 else 0
            if dt == torch.bfloat16:
                worst_bf16_ulp = max(worst_bf16_ulp, ulp)
                worst_bf16_dx = max(worst_bf16_dx, dx_rel)
                worst_bf16_dw = max(worst_bf16_dw, dw_rel)
            else:
                worst_fp32_rel = max(worst_fp32_rel, y_rel, dx_rel, dw_rel)
            details["op_cases"].append({
                "dtype": dt_name, "N": N, "C": C, "y_rel": y_rel, "dx_rel": dx_rel, "dw_rel": dw_rel,
                "y_ulp": ulp, "same_eq_doc_start": ds_eq,
            })

    ok_op = exact_ds_all and (worst_bf16_ulp <= 1) and (worst_bf16_dx <= 5e-3) and (worst_bf16_dw <= 5e-3) and (worst_fp32_rel <= 1e-5)
    summary.append(
        f"[equiv sconv op] N={N} C={list(chans)}: bf16 max_ulp={worst_bf16_ulp} dx_rel={worst_bf16_dx:.2e} "
        f"dw_rel={worst_bf16_dw:.2e}, fp32 worst_rel={worst_fp32_rel:.2e}, same==doc_start={exact_ds_all} -> "
        f"{'PASS' if ok_op else 'FAIL'}"
    )

    # Equal-steps training parity on D512 (20 steps) and D1024 (10 steps)
    train_specs = [("D512", 64 if DRY else 8192, 2 if DRY else 20)]
    if not DRY:
        train_specs.append(("D1024", 16384, 10))
    TR._ce_chunk_c = torch.compile(_ce_chunk) if (DEV.type == "cuda" and not DRY) else None

    for kind, N_tr, n_steps in train_specs:
        clean_mem()
        configure_trunk("d4", do_compile=(not DRY))
        cfg = make_model_cfg(kind, vocab=512 if DRY else 4096, seq_len=N_tr // 2)
        st_ref = build_stages(STOCK_STATIC_SCONV, f"eq_ref_{kind}", do_compile=(not DRY))
        st_scv = build_stages(inkling_static_sconv.static_sconv, f"eq_scv_{kind}", do_compile=(not DRY))
        st_jit = build_stages(static_sconv_jitter, f"eq_jit_{kind}", do_compile=(not DRY))

        batches = []
        rng = np.random.default_rng(900 + N_tr)
        for s in range(n_steps):
            ids_b = torch.from_numpy(rng.integers(0, cfg["vocab"], size=(2, N_tr // 2), dtype=np.int64))
            ids_b[:, 0] = 0
            cu_b = make_cu_seqlens(N_tr, 6, seed=700 + s)
            batches.append((ids_b.flatten().to(DEV), cu_b))

        w_mask = torch.ones(2, N_tr // 2, device=DEV)
        w_mask[:, -1] = 0
        w_mask = w_mask.flatten()

        arm_losses = {}
        arm_g0 = {}
        for arm_name, stages in (("ref", st_ref), ("sr54_sconv", st_scv), ("jitter", st_jit)):
            M._SLIDE_PRE, M._ATTN_POST, M._MLP_POST = stages
            m = M.Inkling2Mini(cfg).to(DEV)
            m.init_weights(0)
            opt = MuonH(m)
            gW = torch.zeros_like(m.lm_head.weight)
            ls = []
            for s, (ids_f, cu_b) in enumerate(batches):
                h = m.hidden(ids_f, cu_b, N_tr // 2)
                tgt = torch.roll(ids_f, -1)
                loss = ChunkedCE.apply(h, m.lm_head.weight, tgt, w_mask, min(2048, N_tr), gW)
                loss.backward()
                m.lm_head.weight.grad = gW
                if s == 0:
                    arm_g0[arm_name] = torch.cat([p.grad.detach().float().flatten() for p in m.parameters()])
                opt.step(0.01, 0.004)
                for p in m.parameters():
                    p.grad = None
                ls.append(float(loss.detach().item()))
            arm_losses[arm_name] = ls
            del m, opt, gW

        ref_l, scv_l, jit_l = np.array(arm_losses["ref"]), np.array(arm_losses["sr54_sconv"]), np.array(arm_losses["jitter"])
        gap_scv = float(np.max(np.abs(scv_l - ref_l) / np.maximum(np.abs(ref_l), 1e-6)))
        gap_jit = float(np.max(np.abs(jit_l - ref_l) / np.maximum(np.abs(ref_l), 1e-6)))
        g0_cos = cos_sim(arm_g0["sr54_sconv"], arm_g0["ref"])
        g0_rel = max_rel(arm_g0["sr54_sconv"], arm_g0["ref"])
        ok_tr = (g0_cos >= 0.9995) and (gap_scv <= max(5.0 * gap_jit, 1e-2))
        details["train_cases"].append({
            "kind": kind, "N": N_tr, "steps": n_steps, "g0_cos": g0_cos, "g0_rel": g0_rel,
            "max_rel_loss_gap_scv": gap_scv, "max_rel_loss_gap_jitter": gap_jit,
            "losses_ref": arm_losses["ref"], "losses_scv": arm_losses["sr54_sconv"], "losses_jit": arm_losses["jitter"],
        })
        summary.append(
            f"[equiv sconv {kind} {n_steps}st] step0_grad_cos={g0_cos:.6f} (rel={g0_rel:.2e}), "
            f"max_loss_gap={gap_scv:.2e} vs jitter={gap_jit:.2e} "
            f"(end {ref_l[-1]:.4f} vs {scv_l[-1]:.4f}) -> {'PASS' if ok_tr else 'CHECK'}"
        )
        del arm_g0

    return {"summary": summary, "details": details}


# --------------------------------------------------------------------------------------------- GPU 1: equiv_ce
def section_equiv_ce():
    summary = []
    details = {"op_cases": [], "train_case": {}}
    TR._ce_chunk_c = torch.compile(_ce_chunk) if (DEV.type == "cuda" and not DRY) else None

    cases = (
        [("dry_64x512", 64, 64, 512, 32, "mask"), ("dry_zero", 32, 64, 512, 16, "zero")]
        if DRY else
        [
            ("owner_65kx128k", 65536, 512, 128256, 8192, "mask"),
            ("scaled_65kx32k", 65536, 1024, 32768, 8192, "mask"),
            ("uneven_10003x128k", 10003, 512, 128256, 4096, "rand_w"),
            ("zero_mask_4kx128k", 4096, 512, 128256, 2048, "zero"),
        ]
    )

    # First check direct in-place softmax kernel ULP on a single chunk
    N_u = 64 if DRY else 4096
    V_u = 512 if DRY else 128256
    g = torch.Generator(device=DEV).manual_seed(42)
    logits0 = torch.randn((N_u, V_u), device=DEV, dtype=torch.bfloat16, generator=g)
    tgt_u = torch.randint(0, V_u, (N_u,), device=DEV, generator=g, dtype=torch.int64)
    w_u = torch.ones((N_u,), device=DEV, dtype=torch.float32)
    inv_u = 1.0 / float(N_u)
    g_ref_u, loss_ref_u = ce_reference(logits0, tgt_u, w_u, inv_u)
    g_inp_u = logits0.clone()
    loss_u = inkling_inplace_ce.inplace_softmax_ce_(g_inp_u, tgt_u, w_u, inv_u)
    chunk_ulp = bf16_max_ulp(g_inp_u, g_ref_u)
    chunk_loss_rel = max_rel(loss_u, loss_ref_u)
    del logits0, g_ref_u, g_inp_u
    clean_mem()
    summary.append(
        f"[equiv ce kernel] {N_u}x{V_u}: loss_rel={chunk_loss_rel:.2e}, grad_logits max_ulp={chunk_ulp} -> "
        f"{'PASS' if chunk_ulp <= 1 and chunk_loss_rel <= 1e-5 else 'FAIL'}"
    )

    for cname, N, D, V, chunk, w_mode in cases:
        clean_mem()
        g = torch.Generator(device=DEV).manual_seed(200 + N + D)
        h0 = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, generator=g)
        W0 = (torch.randn((V, D), device=DEV, dtype=torch.float32, generator=g) / math.sqrt(D))
        tgt = torch.randint(0, V, (N,), device=DEV, generator=g, dtype=torch.int64)
        if w_mode == "zero":
            w = torch.zeros((N,), device=DEV, dtype=torch.float32)
        elif w_mode == "rand_w":
            w = torch.rand((N,), device=DEV, dtype=torch.float32, generator=g)
        else:
            w = torch.ones((N,), device=DEV, dtype=torch.float32)
            w[chunk - 1::chunk] = 0.0

        # Reference (compiled on CUDA so eager 23 GiB chunk scratch never OOMs at V=128k; exact same math)
        hr = h0.clone().requires_grad_(True)
        gWr = torch.empty_like(W0)
        lr = ChunkedCE.apply(hr, W0, tgt, w, chunk, gWr)
        lr.backward()

        hi = h0.clone().requires_grad_(True)
        gWi = torch.empty_like(W0)
        li = inkling_inplace_ce.InplaceChunkedCE.apply(hi, W0, tgt, w, chunk, gWi)
        li.backward()

        if w_mode == "zero":
            z_ok = bool(float(li.item()) == 0.0 and torch.equal(hi.grad, hr.grad) and torch.equal(gWi, gWr))
            l_rel, gh_rel, gw_rel, gh_cos, gw_cos = 0.0, 0.0, 0.0, 1.0, 1.0
        else:
            z_ok = True
            l_rel = max_rel(li, lr)
            gh_rel = max_rel(hi.grad, hr.grad)
            gw_rel = max_rel(gWi, gWr)
            gh_cos = cos_sim(hi.grad, hr.grad)
            gw_cos = cos_sim(gWi, gWr)
        ok = z_ok and (l_rel <= 1e-5) and (gh_cos >= 0.99999) and (gw_cos >= 0.99999)
        details["op_cases"].append({
            "case": cname, "loss_rel": l_rel, "gh_rel": gh_rel, "gw_rel": gw_rel,
            "gh_cos": gh_cos, "gw_cos": gw_cos, "ok": ok,
        })
        summary.append(
            f"[equiv ce {cname}] loss_rel={l_rel:.2e} gh_rel={gh_rel:.2e} (cos={gh_cos:.6f}) "
            f"gw_rel={gw_rel:.2e} (cos={gw_cos:.6f}) -> {'PASS' if ok else 'FAIL'}"
        )
        del h0, W0, hr, hi, gWr, gWi

    # 12-step MuonH + AdamH equal-steps training parity at full V=128,256
    clean_mem()
    N_tr = 64 if DRY else 8192
    V_tr = 512 if DRY else 128256
    n_steps = 2 if DRY else 12
    chunk_tr = 32 if DRY else 2048
    configure_trunk("d4", do_compile=(not DRY))
    st_scv = build_stages(inkling_static_sconv.static_sconv, "ce_eq_scv", do_compile=(not DRY))
    M._SLIDE_PRE, M._ATTN_POST, M._MLP_POST = st_scv
    cfg = make_model_cfg("D512", vocab=V_tr, seq_len=N_tr // 2)

    rng = np.random.default_rng(314)
    batches = []
    for s in range(n_steps):
        ids_b = torch.from_numpy(rng.integers(0, V_tr, size=(2, N_tr // 2), dtype=np.int64))
        ids_b[:, 0] = 0
        batches.append((ids_b.flatten().to(DEV), make_cu_seqlens(N_tr, 6, seed=800 + s)))

    w_mask = torch.ones(2, N_tr // 2, device=DEV)
    w_mask[:, -1] = 0
    w_mask = w_mask.flatten()

    arm_losses, head_g0, trunk_g0 = {}, {}, {}
    for arm_name, ce_cls, jit in (
        ("compiled_ce", ChunkedCE, False),
        ("sr54_inplace_ce", inkling_inplace_ce.InplaceChunkedCE, False),
        ("jitter_ce", ChunkedCE, True),
    ):
        m = M.Inkling2Mini(cfg).to(DEV)
        m.init_weights(0)
        opt = MuonH(m)
        gW = torch.zeros_like(m.lm_head.weight)
        ls = []
        for s, (ids_f, cu_b) in enumerate(batches):
            h = m.hidden(ids_f, cu_b, N_tr // 2)
            tgt = torch.roll(ids_f, -1)
            loss = ce_cls.apply(h, m.lm_head.weight, tgt, w_mask, chunk_tr, gW)
            loss.backward()
            if jit:
                gW.mul_(1.0 + 1e-6 * torch.sin(gW * 9876.5))
            m.lm_head.weight.grad = gW
            if s == 0:
                head_g0[arm_name] = gW.detach().clone()
                trunk_g0[arm_name] = torch.cat([p.grad.detach().float().flatten() for p in opt.muon])
            opt.step(0.01, 0.004)
            for p in m.parameters():
                p.grad = None
            ls.append(float(loss.detach().item()))
        arm_losses[arm_name] = ls
        del m, opt, gW

    r_l = np.array(arm_losses["compiled_ce"])
    i_l = np.array(arm_losses["sr54_inplace_ce"])
    j_l = np.array(arm_losses["jitter_ce"])
    gap_i = float(np.max(np.abs(i_l - r_l) / np.maximum(np.abs(r_l), 1e-6)))
    gap_j = float(np.max(np.abs(j_l - r_l) / np.maximum(np.abs(r_l), 1e-6)))
    h_cos = cos_sim(head_g0["sr54_inplace_ce"], head_g0["compiled_ce"])
    t_cos = cos_sim(trunk_g0["sr54_inplace_ce"], trunk_g0["compiled_ce"])
    details["train_case"] = {
        "N": N_tr, "V": V_tr, "steps": n_steps, "head_g0_cos": h_cos, "trunk_g0_cos": t_cos,
        "max_rel_loss_gap_inplace": gap_i, "max_rel_loss_gap_jitter": gap_j,
        "losses_ref": arm_losses["compiled_ce"], "losses_inplace": arm_losses["sr54_inplace_ce"],
    }
    summary.append(
        f"[equiv ce MuonH {n_steps}st V={V_tr}] head_g0_cos={h_cos:.6f} trunk_g0_cos={t_cos:.6f}, "
        f"max_loss_gap={gap_i:.2e} vs jitter={gap_j:.2e} (end {r_l[-1]:.4f} vs {i_l[-1]:.4f}) -> "
        f"{'PASS' if h_cos >= 0.9999 and gap_i <= max(5.0 * gap_j, 5e-3) else 'CHECK'}"
    )
    return {"summary": summary, "details": details}


# --------------------------------------------------------------------------------------------- GPU 2: iso_sconv
def section_iso_sconv():
    summary = []
    details = {"op_abba": [], "stage_abba": []}
    N = 128 if DRY else 65536
    chans = (64,) if DRY else (256, 512, 1024, 2048)
    cu = make_cu_seqlens(N, 5 if DRY else 17, seed=11)
    doc_start, _, _, same1, same2, same3 = M.build_doc_meta(cu, N, 8192, 1.0)
    c_sconv = torch.compile(STOCK_STATIC_SCONV) if (DEV.type == "cuda" and not DRY) else STOCK_STATIC_SCONV

    for C in chans:
        clean_mem()
        x = torch.randn((N, C), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn((4, 1, C), device=DEV, dtype=torch.float32) * 0.02).detach().requires_grad_(True)
        gy = torch.randn((N, C), device=DEV, dtype=torch.bfloat16)

        def run_eager():
            x.grad = w.grad = None
            STOCK_STATIC_SCONV(x, w, same1, same2, same3).backward(gy)

        def run_comp():
            x.grad = w.grad = None
            c_sconv(x, w, same1, same2, same3).backward(gy)

        def run_scv():
            x.grad = w.grad = None
            inkling_static_sconv.static_sconv(x, w, same1, same2, same3).backward(gy)

        def run_ds():
            x.grad = w.grad = None
            inkling_static_sconv.static_sconv_triton(x, w, doc_start).backward(gy)

        reps = 1 if DRY else 8
        cycles = 1 if DRY else 4
        for fn in (run_eager, run_comp, run_scv, run_ds):
            time_fn(fn, reps=1, warmup=1)
        agg = {"eager": [], "compiled": [], "sr54_sconv": [], "sr54_ds": []}
        order = [("eager", run_eager), ("compiled", run_comp), ("sr54_sconv", run_scv), ("sr54_ds", run_ds)]
        for _ in range(cycles):
            for k, fn in order + list(reversed(order)):
                agg[k].extend(time_fn(fn, reps=reps, warmup=0))
        med = {k: float(np.median(v)) for k, v in agg.items()}
        details["op_abba"].append({"N": N, "C": C, "median_ms": med})
        summary.append(
            f"[iso static_sconv N={N} C={C:4d} fwd+bwd] eager={med['eager']:.3f}ms, compiled={med['compiled']:.3f}ms, "
            f"sr54_sconv={med['sr54_sconv']:.3f}ms ({med['compiled']/max(med['sr54_sconv'],1e-9):.2f}x vs comp, "
            f"{med['eager']/max(med['sr54_sconv'],1e-9):.2f}x vs eager), sr54_ds={med['sr54_ds']:.3f}ms"
        )

    # Compiled stage functions (_SLIDE_PRE, _ATTN_POST, _MLP_POST) at D=512 and D=1024
    stage_kinds = ["D512"] if DRY else ["D512", "D1024"]
    prof_out = []
    for kind in stage_kinds:
        clean_mem()
        cfg = make_model_cfg(kind, vocab=512, seq_len=N // 2)
        blk = M.Block(cfg, 0).to(DEV)   # layer 0 is a sliding-window block
        st_ref = build_stages(STOCK_STATIC_SCONV, f"iso_ref_{kind}", do_compile=(not DRY))
        st_scv = build_stages(inkling_static_sconv.static_sconv, f"iso_scv_{kind}", do_compile=(not DRY))
        D, H, KV, hd = cfg["hidden"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
        q_in = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        attn_out = torch.randn((N, H, hd), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        m_in = torch.randn((N, D), device=DEV, dtype=torch.float32, requires_grad=True)
        gq = torch.randn((N, H, hd), device=DEV, dtype=torch.bfloat16)
        gk = torch.randn((N, KV, hd), device=DEV, dtype=torch.bfloat16)
        ga = torch.randn((N, D), device=DEV, dtype=torch.float32)

        def make_stage_runners(st):
            s_pre, a_post, m_post = st

            def r_pre():
                blk.zero_grad(set_to_none=True)
                q_in.grad = None
                q, k, v, rs, sk = s_pre(
                    q_in, q_in, q_in,
                    blk.q_proj.weight, blk.q_scale,
                    blk.k_proj.weight, blk.k_sconv,
                    blk.v_proj.weight, blk.v_sconv,
                    blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                    same1, same2, same3,
                    blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                )
                torch.autograd.backward((q, k, v), (gq, gk, gk))

            def r_apost():
                blk.zero_grad(set_to_none=True)
                attn_out.grad = q_in.grad = None
                y = a_post(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                           blk.post_attn_sconv, same1, same2, same3)
                y.backward(ga)

            def r_mpost():
                blk.zero_grad(set_to_none=True)
                m_in.grad = None
                y = m_post(m_in, blk.post_attention_layernorm,
                           blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                           blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps)
                y.backward(ga)

            return r_pre, r_apost, r_mpost

        ref_r = make_stage_runners(st_ref)
        scv_r = make_stage_runners(st_scv)
        stage_meds = {}
        for sname, rf, sf in zip(("slide_pre", "attn_post", "mlp_post"), ref_r, scv_r):
            time_fn(rf, reps=1, warmup=1)
            time_fn(sf, reps=1, warmup=1)
            tr_ms, ts_ms = [], []
            reps = 1 if DRY else 5
            cycles = 1 if DRY else 4
            for _ in range(cycles):
                tr_ms.extend(time_fn(rf, reps=reps, warmup=0))
                ts_ms.extend(time_fn(sf, reps=reps, warmup=0))
                ts_ms.extend(time_fn(sf, reps=reps, warmup=0))
                tr_ms.extend(time_fn(rf, reps=reps, warmup=0))
            mr, ms = float(np.median(tr_ms)), float(np.median(ts_ms))
            stage_meds[sname] = (mr, ms)
        # 20 sliding visits * slide_pre + 24 visits * (attn_post + mlp_post)
        step_ref = 20 * stage_meds["slide_pre"][0] + 24 * (stage_meds["attn_post"][0] + stage_meds["mlp_post"][0])
        step_scv = 20 * stage_meds["slide_pre"][1] + 24 * (stage_meds["attn_post"][1] + stage_meds["mlp_post"][1])
        details["stage_abba"].append({"kind": kind, "N": N, "stages_ms": stage_meds,
                                      "est_24visit_ref_ms": step_ref, "est_24visit_scv_ms": step_scv})
        summary.append(
            f"[iso stages {kind} N={N}] slide_pre {stage_meds['slide_pre'][0]:.2f}->{stage_meds['slide_pre'][1]:.2f}ms, "
            f"attn_post {stage_meds['attn_post'][0]:.2f}->{stage_meds['attn_post'][1]:.2f}ms, "
            f"mlp_post {stage_meds['mlp_post'][0]:.2f}->{stage_meds['mlp_post'][1]:.2f}ms | "
            f"20+24+24 sum: {step_ref:.1f}->{step_scv:.1f}ms ({step_scv - step_ref:+.1f}ms)"
        )
        if kind == "D1024":
            prof_out.extend(prof_lines("D1024_slide_pre_ref", ref_r[0], row_limit=8))
            prof_out.extend(prof_lines("D1024_slide_pre_sr54", scv_r[0], row_limit=8))

    return {"summary": prof_out + summary, "details": details}


# --------------------------------------------------------------------------------------------- GPU 3: iso_ce
def section_iso_ce():
    summary = []
    prof_out = []
    details = {"ce_abba": []}
    c_chunk = torch.compile(_ce_chunk) if (DEV.type == "cuda" and not DRY) else _ce_chunk

    specs = (
        [("dry_ce", 64, 64, 512, 32, True)]
        if DRY else
        [
            ("D512_V128k_c8k", 65536, 512, 128256, 8192, True),
            ("D1024_V128k_c8k", 65536, 1024, 128256, 8192, True),
            ("D1024_V32k_c8k", 65536, 1024, 32768, 8192, True),
            ("D512_V128k_c16k", 65536, 512, 128256, 16384, False),
        ]
    )

    for sname, N, D, V, chunk, run_eager in specs:
        clean_mem()
        h = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        W = (torch.randn((V, D), device=DEV, dtype=torch.float32) / math.sqrt(D))
        tgt = torch.randint(0, V, (N,), device=DEV, dtype=torch.int64)
        w = torch.ones((N,), device=DEV, dtype=torch.float32)
        w[chunk - 1::chunk] = 0.0
        gW = torch.empty_like(W)

        def r_eager():
            TR._ce_chunk_c = None
            h.grad = None
            l = ChunkedCE.apply(h, W, tgt, w, chunk, gW)
            l.backward()

        def r_comp():
            TR._ce_chunk_c = c_chunk
            h.grad = None
            l = ChunkedCE.apply(h, W, tgt, w, chunk, gW)
            l.backward()

        def r_inp():
            h.grad = None
            l = inkling_inplace_ce.InplaceChunkedCE.apply(h, W, tgt, w, chunk, gW)
            l.backward()

        arms = ([("eager", r_eager)] if run_eager else []) + [("compiled", r_comp), ("sr54_inplace", r_inp)]
        extra_gb = {}
        for aname, fn in arms:
            clean_mem()
            base_gb = mem_alloc_gb()
            try:
                fn()
                sync()
                extra_gb[aname] = max_mem_gb() - base_gb
            except torch.cuda.OutOfMemoryError:
                extra_gb[aname] = float("nan")
                clean_mem()

        agg = {aname: [] for aname, _ in arms if not math.isnan(extra_gb[aname])}
        live_arms = [(aname, fn) for aname, fn in arms if aname in agg]
        cycles = 1 if DRY else 4
        reps = 1 if DRY else 2
        for _ in range(cycles):
            for aname, fn in live_arms + list(reversed(live_arms)):
                agg[aname].extend(time_fn(fn, reps=reps, warmup=0))
        med = {k: float(np.median(v)) for k, v in agg.items()}
        details["ce_abba"].append({"spec": sname, "N": N, "D": D, "V": V, "chunk": chunk,
                                   "median_ms": med, "extra_gb": extra_gb})
        e_str = f"eager={med['eager']:.1f}ms/{extra_gb['eager']:.2f}GiB, " if "eager" in med else ""
        c_ms, i_ms = med["compiled"], med["sr54_inplace"]
        c_gb, i_gb = extra_gb["compiled"], extra_gb["sr54_inplace"]
        summary.append(
            f"[iso CE {sname}] {e_str}compiled={c_ms:.1f}ms/{c_gb:.2f}GiB, "
            f"sr54_inplace={i_ms:.1f}ms/{i_gb:.2f}GiB ({i_ms - c_ms:+.1f}ms, {c_ms/max(i_ms,1e-9):.3f}x, "
            f"{i_gb - c_gb:+.2f}GiB)"
        )
        if sname == "D512_V128k_c8k":
            prof_out.extend(prof_lines("CE_compiled_D512_V128k", r_comp, row_limit=8))
            prof_out.extend(prof_lines("CE_sr54_inplace_D512_V128k", r_inp, row_limit=8))
        del h, W, tgt, w, gW

    return {"summary": prof_out + summary, "details": details}


# --------------------------------------------------------------------------------------------- Whole-step helper
def run_e2e_factorial(tag: str, kind: str, vocab: int, base_mode: str, include_d3_ref: bool = False,
                      do_score_fwd: bool = False, do_prof: bool = False):
    summary = []
    prof_out = []
    T = 32 if DRY else 32768
    B_loc = 2
    N = B_loc * T
    chunk = 32 if DRY else 8192
    TR._ce_chunk_c = torch.compile(_ce_chunk) if (DEV.type == "cuda" and not DRY) else None

    clean_mem()
    configure_trunk(base_mode, do_compile=(not DRY))
    st_ref = build_stages(STOCK_STATIC_SCONV, f"{tag}_ref", do_compile=(not DRY))
    st_scv = build_stages(inkling_static_sconv.static_sconv, f"{tag}_scv", do_compile=(not DRY))

    cfg = make_model_cfg(kind, vocab=vocab, seq_len=T)
    m = M.Inkling2Mini(cfg).to(DEV)
    m.init_weights(0)
    opt = MuonH(m)
    gW = torch.zeros_like(m.lm_head.weight)

    rng = np.random.default_rng(500)
    ids_b = torch.from_numpy(rng.integers(0, cfg["vocab"], size=(B_loc, T), dtype=np.int64))
    ids_b[:, 0] = 0
    ids_f = ids_b.flatten().to(DEV)
    cu = make_cu_seqlens(N, 8, seed=600)
    tgt = torch.roll(ids_f, -1)
    w_mask = torch.ones(B_loc, T, device=DEV)
    w_mask[:, -1] = 0
    w_mask = w_mask.flatten()

    p = base_mode
    arms = []
    if include_d3_ref:
        arms.append(("d3_base", "d3", st_ref, ChunkedCE))
    arms.extend([
        (f"{p}_base",  base_mode, st_ref, ChunkedCE),
        (f"{p}_sconv", base_mode, st_scv, ChunkedCE),
        (f"{p}_ce",    base_mode, st_ref, inkling_inplace_ce.InplaceChunkedCE),
        (f"{p}_both",  base_mode, st_scv, inkling_inplace_ce.InplaceChunkedCE),
    ])

    def step_once(mode_name, stages, ce_cls):
        if DEV.type == "cuda":
            M._InklingTritonAttn = inkling_attn_fused.InklingAttnFused if mode_name == "d4" else STOCK_ATTN
        M._SLIDE_PRE, M._ATTN_POST, M._MLP_POST = stages
        h = m.hidden(ids_f, cu, T)
        loss = ce_cls.apply(h, m.lm_head.weight, tgt, w_mask, chunk, gW)
        loss.backward()
        m.lm_head.weight.grad = gW
        opt.step(0.0, 0.0)   # lr=0 keeps weights/norms stationary across ABBA while executing full MuonH+AdamH+Adam
        for param in m.parameters():
            param.grad = None

    # Warmup + isolated peak VRAM per arm
    peak_gb = {}
    live_arms = []
    for aname, mode_name, stages, ce_cls in arms:
        clean_mem()
        try:
            step_once(mode_name, stages, ce_cls)
            sync()
            clean_mem()
            step_once(mode_name, stages, ce_cls)
            sync()
            peak_gb[aname] = max_mem_gb()
            live_arms.append((aname, mode_name, stages, ce_cls))
        except torch.cuda.OutOfMemoryError:
            peak_gb[aname] = float("nan")
            for param in m.parameters():
                param.grad = None
            clean_mem()
            summary.append(f"[e2e {tag}] {aname}: OOM at N={N}")

    agg = {aname: [] for aname, _, _, _ in live_arms}
    cycles = 1 if DRY else (2 if kind == "D1024" else 3)
    for _ in range(cycles):
        for aname, mode_name, stages, ce_cls in live_arms + list(reversed(live_arms)):
            agg[aname].extend(time_fn(lambda mn=mode_name, st=stages, cc=ce_cls: step_once(mn, st, cc), reps=1, warmup=0))

    med = {k: float(np.median(v)) for k, v in agg.items()}
    mean = {k: float(np.mean(v)) for k, v in agg.items()}
    base_key = f"{p}_base"
    base_ms = med.get(base_key, 0.0)
    base_mem = peak_gb.get(base_key, 0.0)
    for aname, _, _, _ in live_arms:
        ms = med[aname]
        sp = (base_ms / ms) if (base_ms > 0 and ms > 0) else 1.0
        summary.append(
            f"[e2e {tag} N={N}] {aname:9s}: median {ms:7.1f} ms (mean {mean[aname]:7.1f} ms, "
            f"{ms - base_ms:+6.1f} ms, {sp:.4f}x vs {base_key}), peak {peak_gb[aname]:5.2f} GiB "
            f"({peak_gb[aname] - base_mem:+5.2f} GiB)"
        )

    if do_prof and len(live_arms) >= 2:
        b_arm = [a for a in live_arms if a[0] == base_key][0]
        f_arm = [a for a in live_arms if a[0] == f"{p}_both"][0]
        prof_out.extend(prof_lines(f"{tag}_{b_arm[0]}", lambda: step_once(b_arm[1], b_arm[2], b_arm[3]), row_limit=10))
        prof_out.extend(prof_lines(f"{tag}_{f_arm[0]}", lambda: step_once(f_arm[1], f_arm[2], f_arm[3]), row_limit=10))

    score_meds = {}
    if do_score_fwd:
        ids_1w = ids_f[:T]
        cu_1w = make_cu_seqlens(T, 4, seed=601)
        m.eval()
        comp_full_pre, comp_msg_gate = M._FULL_PRE, M._MSG_GATE

        @torch.no_grad()
        def run_score(mode_name, stages, use_comp: bool):
            configure_trunk(mode_name, do_compile=False)
            if use_comp:
                M._FULL_PRE, M._MSG_GATE = comp_full_pre, comp_msg_gate
            M._SLIDE_PRE, M._ATTN_POST, M._MLP_POST = stages
            return m.hidden(ids_1w, cu_1w, T)

        st_ref_eager = build_stages(STOCK_STATIC_SCONV, f"{tag}_sref_e", do_compile=False)
        st_scv_eager = build_stages(inkling_static_sconv.static_sconv, f"{tag}_sscv_e", do_compile=False)
        h_stock = run_score("stock", st_ref_eager, False).clone()
        h_sr54 = run_score(base_mode, st_scv_eager, False).clone()
        s_rel = max_rel(h_sr54, h_stock)
        s_ulp = bf16_max_ulp(h_sr54, h_stock)
        del h_stock, h_sr54

        s_arms = [
            ("stock_eager", "stock", st_ref_eager, False),
            (f"{base_mode}_eager_sr54", base_mode, st_scv_eager, False),
            (f"{base_mode}_comp_ref", base_mode, st_ref, True),
            (f"{base_mode}_comp_sr54", base_mode, st_scv, True),
        ]
        for sname, smode, sst, scomp in s_arms:
            time_fn(lambda mn=smode, st=sst, uc=scomp: run_score(mn, st, uc), reps=1, warmup=1)
        s_agg = {sname: [] for sname, _, _, _ in s_arms}
        s_reps = 1 if DRY else 4
        for _ in range(1 if DRY else 3):
            for sname, smode, sst, scomp in s_arms + list(reversed(s_arms)):
                s_agg[sname].extend(time_fn(lambda mn=smode, st=sst, uc=scomp: run_score(mn, st, uc), reps=s_reps, warmup=0))
        score_meds = {k: float(np.median(v)) for k, v in s_agg.items()}
        st_ms = score_meds["stock_eager"]
        summary.append(
            f"[score hidden {kind} T={T} rel={s_rel:.2e} ulp={s_ulp}] "
            + ", ".join(f"{k}={v:.2f}ms ({st_ms/max(v,1e-9):.2f}x)" for k, v in score_meds.items())
        )

    del m, opt, gW
    clean_mem()
    return {
        "summary": prof_out + summary,
        "details": {"tag": tag, "kind": kind, "vocab": vocab, "N": N, "median_ms": med,
                    "mean_ms": mean, "peak_gb": peak_gb, "score_hidden_ms": score_meds},
    }


SECTIONS = {
    "equiv_sconv": section_equiv_sconv,
    "equiv_ce": section_equiv_ce,
    "iso_sconv": section_iso_sconv,
    "iso_ce": section_iso_ce,
    "e2e_d512_d3": lambda: run_e2e_factorial("D512_V128k_d3", "D512", 128256, "d3", do_score_fwd=True),
    "e2e_d512_d4": lambda: run_e2e_factorial("D512_V128k_d4", "D512", 128256, "d4", do_score_fwd=True, do_prof=True),
    "e2e_d1024_v128k": lambda: run_e2e_factorial("D1024_V128k_d4", "D1024", 128256, "d4"),
    "e2e_d1024_v32k": lambda: run_e2e_factorial("D1024_V32k_d4", "D1024", 32768, "d4",
                                                 include_d3_ref=True, do_score_fwd=True, do_prof=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True, choices=sorted(SECTIONS.keys()))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    res = SECTIONS[args.section]()
    res["section"] = args.section
    res["elapsed_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    for ln in res["summary"]:
        print(ln, flush=True)


if __name__ == "__main__":
    main()
