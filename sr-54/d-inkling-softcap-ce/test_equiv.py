"""Equivalence suite for `inkling_softcap_ce` against verbatim stock and `sr-51` softcap+prebias `ChunkedCE`.

Covers:
1. Both `TRITON_INTERPRET=0` (CPU exact path) and `TRITON_INTERPRET=1` (`@triton.jit` kernel execution).
2. Verbatim 6-arg `/opt/start/arch/inkling_2_mini/train.py::ChunkedCE` (`linear`, `bias=None`).
3. Verbatim 8-arg `sr-51/inkling2-prebias-fused/recipe/train.py::ChunkedCE` (`linear`, `tanh30`, `asym23` + `bias[V]`).
4. Arbitrary `tanh:20`, `asym:18:3.5:6.0`, `linear:0.85`, `z_loss=1e-4`, trainable `bias` (`requires_grad=True` &
   `dbias_out` side buffer), masked rows (`w_r == 0.0`), all-zero `w`, extreme logits (`±400`), non-multiple-of-tile
   `V=513, 2053`, `V=32,768`, and `V=128,256`.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_softcap_ce as C  # noqa: E402


def ref_ce_chunk(h, W, tgt, w, inv_n, out, bias=None, head_mode="linear", z_loss=0.0, dbias_acc=None):
    """Exact reference matching verbatim stock `_ce_chunk` and `sr-51` `_ce_chunk` (+ optional `z_loss`, `dbias`)."""
    raw = (h @ W.t()).float()
    b = bias.float().unsqueeze(0) if bias is not None else 0.0
    mode_id, cap, shift, inv_temp, jac_scale, scale = C.parse_head_spec(head_mode)
    if mode_id == C.MODE_LINEAR:
        logits = raw * scale + b
        jac = None if scale == 1.0 else scale
    elif mode_id == C.MODE_TANH:
        t = torch.tanh(raw * inv_temp)
        logits = cap * t + b
        jac = (1.0 - t * t) if jac_scale == 1.0 else (jac_scale * (1.0 - t * t))
    else:
        u = torch.sigmoid((raw + shift) * inv_temp)
        logits = cap * u + b
        jac = jac_scale * u * (1.0 - u)

    lse = torch.logsumexp(logits, -1)
    tl_val = logits.gather(1, tgt[:, None]).squeeze(1)
    if z_loss != 0.0:
        loss = (((lse - tl_val) + z_loss * lse * lse) * w).sum()
        p_mult = (1.0 + 2.0 * z_loss * lse)[:, None]
    else:
        loss = ((lse - tl_val) * w).sum()
        p_mult = 1.0
    dp = p_mult * torch.exp(logits - lse[:, None]) - F.one_hot(tgt, logits.shape[1]).to(logits.dtype)
    row_sc = (w * inv_n)[:, None]
    if dbias_acc is not None:
        dbias_acc.add_((dp * row_sc).sum(dim=0))
    if jac is not None:
        dp = dp * jac
    out.copy_((dp * row_sc).to(torch.bfloat16))
    return loss


class RefChunkedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out, *extra):
        bias = extra[0] if len(extra) >= 1 else None
        head_mode = extra[1] if len(extra) >= 2 else "linear"
        dbias_out = extra[2] if len(extra) >= 3 else None
        z_loss = float(extra[3]) if len(extra) >= 4 else 0.0
        need_bg = isinstance(bias, torch.Tensor) and bias.requires_grad
        dbias_acc = torch.zeros((W32.shape[0],), dtype=torch.float32, device=h.device) if (dbias_out is not None or need_bg) else None
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            loss += ref_ce_chunk(
                h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk],
                bias=bias, head_mode=head_mode, z_loss=z_loss, dbias_acc=dbias_acc,
            )
        gW_out.copy_(g.t() @ h)
        gh = g @ W
        del g
        if dbias_out is not None and dbias_acc is not None:
            dbias_out.copy_(dbias_acc.to(dbias_out.dtype))
        ctx.n_extra = len(extra)
        ctx.need_bg = need_bg
        ctx.bias_dtype = bias.dtype if need_bg else None
        if need_bg:
            ctx.save_for_backward(gh, dbias_acc)
        else:
            ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        if ctx.need_bg:
            gh, dbias_acc = ctx.saved_tensors
            gb = (dbias_acc * go.float()).to(ctx.bias_dtype)
        else:
            (gh,) = ctx.saved_tensors
            gb = None
        ex = [None] * ctx.n_extra
        if ctx.n_extra >= 1 and ctx.need_bg:
            ex[0] = gb
        return (gh * go.to(gh.dtype), None, None, None, None, None, *ex)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double(), b.double()
    diff = (a64 - b64).norm().item()
    return 0.0 if diff == 0.0 else diff / max(b64.norm().item(), 1e-30)


def bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.numel() == 0:
        return 0
    ua = a.view(torch.int16).to(torch.int32)
    ub = b.view(torch.int16).to(torch.int32)
    both_zero = ((ua & 0x7FFF) == 0) & ((ub & 0x7FFF) == 0)
    same_sign = (ua ^ ub) >= 0
    ulp = torch.where(both_zero, torch.zeros_like(ua), torch.where(same_sign, (ua - ub).abs(), 999))
    return int(ulp.max().item())


def run_case(
    name: str, N: int, D: int, V: int, chunk: int,
    head_mode: str | None, bias_kind: str, z_loss: float,
    w_mode: str, tgt_mode: str, scale: float,
    device: str, g: torch.Generator, interp: bool,
) -> tuple[bool, str]:
    h0 = (torch.randn(N, D, generator=g) * scale).to(device, torch.bfloat16)
    W0 = (torch.randn(V, D, generator=g) / (D ** 0.5)).to(device, torch.float32)
    go = torch.tensor(1.375, dtype=torch.float32, device=device)

    if tgt_mode == "last":
        tgt = torch.full((N,), V - 1, dtype=torch.int64, device=device)
    elif tgt_mode == "zero":
        tgt = torch.zeros((N,), dtype=torch.int64, device=device)
    else:
        tgt = torch.randint(0, V, (N,), generator=g, dtype=torch.int64).to(device)

    if w_mode == "zero":
        w = torch.zeros((N,), dtype=torch.float32, device=device)
    elif w_mode == "sparse_role":
        w = torch.where(torch.rand(N, generator=g) < 0.35, torch.rand(N, generator=g) * 1.5, torch.zeros(N)).to(device, torch.float32)
    elif w_mode == "win_mask":
        w = torch.ones((N,), dtype=torch.float32, device=device)
        w[-1] = 0.0
    else:
        w = (torch.rand(N, generator=g) + 0.1).to(device, torch.float32)

    if bias_kind == "none":
        b0 = None
    else:
        # Realistic Zipfian log-marginal prior centered to zero mean
        ranks = torch.arange(1, V + 1, dtype=torch.float32, device=device)
        perm = torch.randperm(V, generator=g).to(device)
        b_raw = -1.05 * torch.log(ranks[perm])
        b_raw = b_raw - b_raw.mean()
        b0 = b_raw.to(torch.bfloat16 if bias_kind == "bf16" else torch.float32)

    train_bias = (bias_kind == "trainable")
    use_dbias_buf = (bias_kind == "side_buf")

    # 1. Direct chunk-level `g` parity
    Wb = W0.to(torch.bfloat16)
    inv_n = 1.0 / w.sum().clamp(min=1.0)
    g_ref = torch.empty((N, V), dtype=torch.bfloat16, device=device)
    g_new = torch.empty((N, V), dtype=torch.bfloat16, device=device)
    db_ref = torch.zeros((V,), dtype=torch.float32, device=device) if use_dbias_buf else None
    db_new = torch.zeros((V,), dtype=torch.float32, device=device) if use_dbias_buf else None
    for i in range(0, N, chunk):
        ref_ce_chunk(h0[i:i + chunk], Wb, tgt[i:i + chunk], w[i:i + chunk], inv_n, g_ref[i:i + chunk],
                     bias=b0, head_mode=head_mode or "linear", z_loss=z_loss, dbias_acc=db_ref)
        C.ce_chunk_softcap(h0[i:i + chunk], Wb, tgt[i:i + chunk], w[i:i + chunk], inv_n, g_new[i:i + chunk],
                           bias=b0, head_mode=head_mode or "linear", z_loss=z_loss, dbias_acc=db_new)

    # 2. Full `ChunkedCE.apply` (6-arg, 8-arg, or 10-arg)
    hr = h0.detach().clone().requires_grad_(True)
    hn = h0.detach().clone().requires_grad_(True)
    gW_ref = torch.empty((V, D), dtype=torch.bfloat16, device=device)
    gW_new = torch.empty((V, D), dtype=torch.bfloat16, device=device)

    if head_mode is None and b0 is None and z_loss == 0.0:
        # 6-arg stock call signature
        loss_ref = RefChunkedCE.apply(hr, W0, tgt, w, chunk, gW_ref)
        loss_new = C.SoftcapChunkedCE.apply(hn, W0, tgt, w, chunk, gW_new)
        db_rel = 0.0
    elif not train_bias and not use_dbias_buf and z_loss == 0.0:
        # 8-arg `sr-51` call signature
        loss_ref = RefChunkedCE.apply(hr, W0, tgt, w, chunk, gW_ref, b0, head_mode)
        loss_new = C.SoftcapChunkedCE.apply(hn, W0, tgt, w, chunk, gW_new, b0, head_mode)
        db_rel = 0.0
    elif train_bias:
        br = b0.detach().clone().requires_grad_(True)
        bn = b0.detach().clone().requires_grad_(True)
        loss_ref = RefChunkedCE.apply(hr, W0, tgt, w, chunk, gW_ref, br, head_mode, None, z_loss)
        loss_new = C.SoftcapChunkedCE.apply(hn, W0, tgt, w, chunk, gW_new, bn, head_mode, None, z_loss)
    else:
        dbo_ref = torch.empty((V,), dtype=torch.float32, device=device)
        dbo_new = torch.empty((V,), dtype=torch.float32, device=device)
        loss_ref = RefChunkedCE.apply(hr, W0, tgt, w, chunk, gW_ref, b0, head_mode, dbo_ref, z_loss)
        loss_new = C.SoftcapChunkedCE.apply(hn, W0, tgt, w, chunk, gW_new, b0, head_mode, dbo_new, z_loss)

    loss_ref.backward(go)
    loss_new.backward(go)
    if train_bias:
        db_rel = rel(bn.grad, br.grad)
    elif use_dbias_buf:
        db_rel = max(rel(db_new, db_ref), rel(dbo_new, dbo_ref))

    ulp_g = bf16_max_ulp(g_new, g_ref)
    loss_rel = 0.0 if loss_new.item() == loss_ref.item() else abs(loss_new.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-12)
    gw_rel = rel(gW_new, gW_ref)
    gh_rel = rel(hn.grad, hr.grad)
    exact_all = (
        torch.equal(loss_new, loss_ref)
        and torch.equal(g_new.view(torch.int16), g_ref.view(torch.int16))
        and torch.equal(gW_new, gW_ref)
        and torch.equal(hn.grad, hr.grad)
        and (db_rel == 0.0)
    )

    if not interp and device == "cpu":
        ok = (loss_rel <= 1e-7) and (ulp_g == 0) and (gw_rel == 0.0) and (gh_rel == 0.0) and (db_rel <= 1e-7)
        if head_mode is None and b0 is None and z_loss == 0.0:
            ok &= exact_all
    else:
        ok = (loss_rel <= 1e-5) and (ulp_g <= 1) and (gw_rel <= 8e-3) and (gh_rel <= 8e-3) and (db_rel <= 1e-5)
        if w_mode == "zero":
            ok &= torch.equal(g_new, g_ref) and torch.equal(gW_new, gW_ref) and torch.equal(hn.grad, hr.grad) and (loss_new.item() == 0.0)

    msg = (
        f"  {name:32s} | {'PASS' if ok else 'FAIL'} | exact={str(exact_all):5s} "
        f"ulp_g={ulp_g} loss_rel={loss_rel:.2e} gW_rel={gw_rel:.2e} gh_rel={gh_rel:.2e} db_rel={db_rel:.2e}"
    )
    return ok, msg


def run_suite(device: str, interp: bool) -> bool:
    os.environ["TRITON_INTERPRET"] = "1" if interp else "0"
    label = "TRITON_INTERPRET=1 (@triton.jit)" if interp else f"{device} path"
    print(f"=== inkling_softcap_ce suite: {label} ===", flush=True)
    g = torch.Generator().manual_seed(20261202)

    cases = [
        ("stock_6arg_65x256_c17", 65, 64, 256, 17, None, "none", 0.0, "sparse_role", "rand", 1.0),
        ("masked_allzero_asym23", 33, 32, 513, 17, "asym23", "fp32", 0.0, "zero", "last", 1.0),
        ("sr51_asym23_prebias_65x513", 65, 48, 513, 17, "asym23", "fp32", 0.0, "sparse_role", "rand", 1.5),
        ("sr51_tanh30_prebias_33x2053", 33, 48, 2053, 16, "tanh30", "fp32", 0.0, "frac", "rand", 4.0),
        ("sr51_linear_prebias_bf16", 29, 32, 513, 11, "linear", "bf16", 0.0, "win_mask", "last", 1.0),
        ("extreme_raw400_tanh30", 17, 32, 513, 9, "tanh30", "fp32", 0.0, "frac", "zero", 40.0),
        ("extreme_raw400_asym23", 17, 32, 513, 9, "asym23", "fp32", 0.0, "frac", "last", 40.0),
        ("custom_asym_zloss_trainbias", 35, 32, 513, 13, "asym:18:3.5:6.0", "trainable", 1e-4, "sparse_role", "rand", 2.0),
        ("custom_tanh20_dbias_sidebuf", 35, 32, 513, 13, "tanh:20", "side_buf", 1e-4, "frac", "rand", 2.5),
        ("temp_scale_linear_0.85", 25, 32, 513, 10, "linear:0.85", "trainable", 0.0, "frac", "rand", 1.2),
    ]
    if not interp:
        cases.extend([
            ("v32k_asym23_prebias_129x32768", 129, 64, 32768, 64, "asym23", "fp32", 0.0, "sparse_role", "rand", 1.5),
            ("v128k_asym23_prebias_129x128k", 129, 64, 128256, 64, "asym23", "fp32", 0.0, "sparse_role", "last", 1.5),
            ("v128k_tanh30_prebias_129x128k", 129, 64, 128256, 64, "tanh30", "fp32", 0.0, "sparse_role", "rand", 3.0),
        ])

    ok_all = True
    for c_args in cases:
        ok, msg = run_case(*c_args, device=device, g=g, interp=interp)
        print(msg, flush=True)
        ok_all &= ok

    if interp:
        # Pure-FP32 kernel check across all 3 modes (eliminates BF16 interpreter truncation -> ~1e-7 exactness)
        for hm in ("linear:0.9", "tanh30", "asym23"):
            N, V = 33, 1031
            raw = torch.randn(N, V, generator=g, dtype=torch.float32, device=device) * 12.0
            bias = torch.randn(V, generator=g, dtype=torch.float32, device=device)
            tgt = torch.randint(0, V, (N,), generator=g, dtype=torch.int64, device=device)
            w = torch.rand(N, generator=g, dtype=torch.float32, device=device) + 0.1
            w[0] = 0.0
            inv_n = 1.0 / w.sum().clamp(min=1.0)
            z_loss = 1e-4

            raw_req = raw.detach().clone().requires_grad_(True)
            bias_req = bias.detach().clone().requires_grad_(True)
            mid, cap, shift, inv_t, _, sc = C.parse_head_spec(hm)
            if mid == C.MODE_LINEAR:
                lg = raw_req * sc + bias_req
            elif mid == C.MODE_TANH:
                lg = cap * torch.tanh(raw_req * inv_t) + bias_req
            else:
                lg = cap * torch.sigmoid((raw_req + shift) * inv_t) + bias_req
            lse = torch.logsumexp(lg, -1)
            tl_v = lg.gather(1, tgt[:, None]).squeeze(1)
            loss_ref = (((lse - tl_v) + z_loss * lse * lse) * w).sum()
            (loss_ref * inv_n).backward()

            g_new = raw.clone()
            db_new = torch.zeros_like(bias)
            loss_new = C.inplace_softcap_ce_(g_new, tgt, w, inv_n, bias=bias, head_mode=hm, z_loss=z_loss, dbias_acc=db_new)
            l_rel = abs(loss_new.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-12)
            g_rel = rel(g_new, raw_req.grad)
            b_rel = rel(db_new, bias_req.grad)
            ok_f32 = (l_rel <= 2e-6) and (g_rel <= 2e-6) and (b_rel <= 2e-6)
            print(f"  {('fp32_' + hm):32s} | {'PASS' if ok_f32 else 'FAIL'} | loss_rel={l_rel:.2e} g_rel={g_rel:.2e} db_rel={b_rel:.2e}", flush=True)
            ok_all &= ok_f32

    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--single-mode", action="store_true")
    args = ap.parse_args()

    cur_interp = os.environ.get("TRITON_INTERPRET") == "1"
    ok = run_suite(args.device, cur_interp)
    if args.device == "cpu" and not args.single_mode and not cur_interp:
        env = dict(os.environ, TRITON_INTERPRET="1")
        cmd = [sys.executable, "-IB", os.path.abspath(__file__), "--device", "cpu", "--single-mode"]
        rc = subprocess.run(cmd, env=env).returncode
        ok = ok and (rc == 0)
    print("OVERALL:", "ALL PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
