"""Equivalence suite for `inkling_inplace_ce` against verbatim `/opt/start/arch/inkling_2_mini/train.py`.

Covers:
1. Both `CPU custom/fallback` (`TRITON_INTERPRET=0`, bitwise exact) and `@triton.jit` (`TRITON_INTERPRET=1`).
2. Single masked row (`N=1, w=[0]`), all-zero multi-chunk (`N=65, chunk=17`), uneven tails (`N=65, V=256, chunk=17`
   and `N=257, V=4096, chunk=64` — the exact fixtures that caught `sr-56/inkling-stream-ce`), non-multiple `V=513`
   and `V=2053`, repeated edge targets (`0`, `V-1`), extreme logit dynamic range, and full `V=128,256` (`N=257`).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_inplace_ce as C  # noqa: E402


def owner_ce_chunk(h, W, tgt, w, inv_n, out):
    """Verbatim `/opt/start/arch/inkling_2_mini/train.py::_ce_chunk`."""
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, -1)
    tl = logits.gather(1, tgt[:, None]).squeeze(1)
    loss = ((lse - tl) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p = p - F.one_hot(tgt, logits.shape[1]).to(p.dtype)
    out.copy_((p * (w * inv_n)[:, None]).to(torch.bfloat16))
    return loss


class OwnerChunkedCE(torch.autograd.Function):
    """Verbatim `/opt/start/arch/inkling_2_mini/train.py::ChunkedCE`."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out):
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            loss += owner_ce_chunk(h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk])
        gW_out.copy_(g.t() @ h)
        gh = g @ W
        del g
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double(), b.double()
    denom = b64.norm().item()
    diff = (a64 - b64).norm().item()
    return 0.0 if diff == 0.0 else diff / max(denom, 1e-30)


def bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.numel() == 0:
        return 0
    ua = a.view(torch.int16).to(torch.int32)
    ub = b.view(torch.int16).to(torch.int32)
    both_zero = ((ua & 0x7FFF) == 0) & ((ub & 0x7FFF) == 0)
    same_sign = (ua ^ ub) >= 0
    ulp = torch.where(both_zero, torch.zeros_like(ua), torch.where(same_sign, (ua - ub).abs(), 999))
    return int(ulp.max().item())


def run_case(name: str, N: int, D: int, V: int, chunk: int, w_mode: str, tgt_mode: str, scale: float, device: str, g: torch.Generator, interp: bool) -> tuple[bool, str]:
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
        w = torch.where(
            torch.rand(N, generator=g) < 0.35,
            torch.rand(N, generator=g) * 1.5,
            torch.zeros(N),
        ).to(device, torch.float32)
    elif w_mode == "win_mask":
        w = torch.ones((N,), dtype=torch.float32, device=device)
        w[-1] = 0.0
    else:
        w = (torch.rand(N, generator=g) + 0.1).to(device, torch.float32)

    # Compare chunk-level `g` buffer directly first
    Wb = W0.to(torch.bfloat16)
    inv_n = 1.0 / w.sum().clamp(min=1.0)
    g_ref = torch.empty((N, V), dtype=torch.bfloat16, device=device)
    g_new = torch.empty((N, V), dtype=torch.bfloat16, device=device)
    l_ref_sum = torch.zeros((), dtype=torch.float32, device=device)
    l_new_sum = torch.zeros((), dtype=torch.float32, device=device)
    for i in range(0, N, chunk):
        l_ref_sum = l_ref_sum + owner_ce_chunk(h0[i:i + chunk], Wb, tgt[i:i + chunk], w[i:i + chunk], inv_n, g_ref[i:i + chunk])
        l_new_sum = l_new_sum + C.ce_chunk_inplace(h0[i:i + chunk], Wb, tgt[i:i + chunk], w[i:i + chunk], inv_n, g_new[i:i + chunk])

    # Compare full ChunkedCE (`loss`, `gW`, `gh`)
    hr = h0.detach().clone().requires_grad_(True)
    gW_ref = torch.empty((V, D), dtype=torch.bfloat16, device=device)
    loss_ref = OwnerChunkedCE.apply(hr, W0, tgt, w, chunk, gW_ref)
    loss_ref.backward(go)

    hn = h0.detach().clone().requires_grad_(True)
    gW_new = torch.empty((V, D), dtype=torch.bfloat16, device=device)
    loss_new = C.InplaceChunkedCE.apply(hn, W0, tgt, w, chunk, gW_new)
    loss_new.backward(go)

    ulp_g = bf16_max_ulp(g_new, g_ref)
    raw_g_exact = torch.equal(g_new.view(torch.int16), g_ref.view(torch.int16))
    exact_all = (
        torch.equal(loss_new, loss_ref)
        and raw_g_exact
        and torch.equal(gW_new, gW_ref)
        and torch.equal(hn.grad, hr.grad)
    )
    loss_rel = abs(loss_new.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-12)
    gw_rel = rel(gW_new, gW_ref)
    gh_rel = rel(hn.grad, hr.grad)

    if not interp and device == "cpu":
        ok = exact_all
    else:
        # Triton's Python interpreter truncates fp32->bf16 (<=1 ULP, ~4e-3 bias vs RNE); SM90 cvt.rn.bf16.f32 uses RNE.
        ok = (loss_rel <= 1e-5) and (ulp_g <= 1) and (gw_rel <= 8e-3) and (gh_rel <= 8e-3)
        if w_mode == "zero":
            ok &= torch.equal(g_new, g_ref) and torch.equal(gW_new, gW_ref) and torch.equal(hn.grad, hr.grad) and (loss_new.item() == 0.0)
    msg = (
        f"  {name:28s} | {'PASS' if ok else 'FAIL'} | exact={str(exact_all):5s} "
        f"ulp_g={ulp_g} loss_rel={loss_rel:.2e} gW_rel={gw_rel:.2e} gh_rel={gh_rel:.2e}"
    )
    return ok, msg


def run_suite(device: str, interp: bool) -> bool:
    os.environ["TRITON_INTERPRET"] = "1" if interp else "0"
    mode = "TRITON_INTERPRET=1 (@triton.jit)" if interp else f"{device} path"
    print(f"=== inkling_inplace_ce suite: {mode} ===", flush=True)
    g = torch.Generator().manual_seed(20261202)

    cases = [
        ("single_masked_1x256", 1, 32, 256, 17, "zero", "rand", 1.0),
        ("all_zero_65x513_c17", 65, 32, 513, 17, "zero", "last", 1.0),
        ("sr56_trap_65x256_c17", 65, 64, 256, 17, "sparse_role", "rand", 1.0),
        ("nonmult_33x2053_c16", 33, 48, 2053, 16, "frac", "rand", 1.0),
        ("rep_last_19x513_c8", 19, 32, 513, 8, "win_mask", "last", 1.0),
        ("extreme_range_17x513", 17, 32, 513, 9, "frac", "zero", 8.0),
    ]
    if not interp:
        cases.extend([
            ("sr56_trap_257x4096_c64", 257, 64, 4096, 64, "sparse_role", "rand", 1.0),
            ("owner_vocab_257x128256", 257, 64, 128256, 128, "sparse_role", "last", 1.0),
        ])

    ok_all = True
    for args in cases:
        ok, msg = run_case(*args, device=device, g=g, interp=interp)
        print(msg, flush=True)
        ok_all &= ok

    if interp:
        # Pure-FP32 kernel check (no bf16 interpreter truncation): verifies online-softmax math to ~1e-7
        N, V = 33, 2053
        logits = torch.randn(N, V, generator=g, dtype=torch.float32, device=device) * 4.0
        tgt = torch.randint(0, V, (N,), generator=g, dtype=torch.int64, device=device)
        w = (torch.rand(N, generator=g, dtype=torch.float32, device=device) + 0.1)
        w[0] = 0.0
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        lse = torch.logsumexp(logits, -1)
        loss_ref = ((lse - logits.gather(1, tgt[:, None]).squeeze(1)) * w).sum()
        g_ref = (torch.exp(logits - lse[:, None]) - F.one_hot(tgt, V).float()) * (w * inv_n)[:, None]
        g_new = logits.clone()
        loss_new = C.inplace_softmax_ce_(g_new, tgt, w, inv_n)
        f32_l_rel = abs(loss_new.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-12)
        f32_g_rel = rel(g_new, g_ref)
        ok_f32 = (f32_l_rel <= 1e-6) and (f32_g_rel <= 1e-6)
        print(f"  {'fp32_kernel_33x2053':28s} | {'PASS' if ok_f32 else 'FAIL'} | f32_loss_rel={f32_l_rel:.2e} f32_g_rel={f32_g_rel:.2e}", flush=True)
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
