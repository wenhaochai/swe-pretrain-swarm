"""Multi-step `Inkling2Mini` + `MuonH` equal-step parity test across `linear` (6-arg), `tanh30`, and `asym23` (8-arg).

Verifies `inkling_softcap_ce.patch(T)` against:
1. Stock `/opt/start/arch/inkling_2_mini/train.py` (6-arg `ChunkedCE`), and
2. `sr-51/inkling2-prebias-fused` 8-arg softcap + log-marginal pre-bias `ChunkedCE` (`tanh30` & `asym23`).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_softcap_ce as C  # noqa: E402


def load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def sr51_ref_ce_chunk(h, W, tgt, w, inv_n, out, bias, head_mode, jitter: bool = False):
    """Verbatim `sr-51/inkling2-prebias-fused/recipe/train.py::_ce_chunk` (+ optional `1e-6` jitter floor)."""
    raw = (h @ W.t()).float()
    if jitter:
        raw = raw * (1.0 + 1e-6 * torch.sin(raw * 12345.6789))
    if head_mode == "tanh30":
        t = torch.tanh(raw * (1.0 / 30.0))
        logits = 30.0 * t + bias
        jac = 1.0 - t * t
    elif head_mode == "asym23":
        unit = torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
        logits = 23.0 * unit + bias
        jac = (23.0 / 7.5) * unit * (1.0 - unit)
    elif head_mode == "linear":
        logits = raw + bias
        jac = None
    else:
        raise ValueError(head_mode)
    lse = torch.logsumexp(logits, -1)
    tl_val = logits.gather(1, tgt[:, None]).squeeze(1)
    loss = ((lse - tl_val) * w).sum()
    p = torch.exp(logits - lse[:, None]) - F.one_hot(tgt, logits.shape[1]).to(logits.dtype)
    if jac is not None:
        p = p * jac
    out.copy_((p * (w * inv_n)[:, None]).to(torch.bfloat16))
    return loss


def make_sr51_ce(jitter: bool = False):
    class SR51ChunkedCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h, W32, tgt, w, chunk, gW_out, bias, head_mode):
            W = W32.to(torch.bfloat16)
            inv_n = 1.0 / w.sum().clamp(min=1.0)
            g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
            loss = torch.zeros((), device=h.device, dtype=torch.float32)
            for i in range(0, h.shape[0], chunk):
                loss += sr51_ref_ce_chunk(h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk],
                                          bias, head_mode, jitter=jitter)
            gW_out.copy_(g.t() @ h)
            gh = g @ W
            del g
            ctx.save_for_backward(gh)
            return loss * inv_n

        @staticmethod
        def backward(ctx, go):
            (gh,) = ctx.saved_tensors
            return gh * go.to(gh.dtype), None, None, None, None, None, None, None

    return SR51ChunkedCE


def run_arm(arm: str, head_mode: str | None, args) -> dict:
    tag = f"{arm}_{head_mode}_{os.environ.get('TRITON_INTERPRET', '0')}"
    M = load_mod(os.path.join(args.model_dir, "model.py"), f"inkling_m_{tag}")
    sys.modules["model"] = M
    T = load_mod(os.path.join(args.model_dir, "train.py"), f"inkling_t_{tag}")

    if head_mode is not None:
        if arm == "ref":
            T.ChunkedCE = make_sr51_ce(jitter=False)
        elif arm == "jitter":
            T.ChunkedCE = make_sr51_ce(jitter=True)
        elif arm == "softcap_ce":
            C.patch(T)
    else:
        if arm == "softcap_ce":
            C.patch(T)
        elif arm == "jitter":
            orig_c = T._ce_chunk

            def j_chunk(h, W, tgt, w, inv_n, out):
                raw = (h @ W.t()).float()
                raw = raw * (1.0 + 1e-6 * torch.sin(raw * 12345.6789))
                lse = torch.logsumexp(raw, -1)
                tl_v = raw.gather(1, tgt[:, None]).squeeze(1)
                loss = ((lse - tl_v) * w).sum()
                p = torch.exp(raw - lse[:, None]) - F.one_hot(tgt, raw.shape[1]).to(raw.dtype)
                out.copy_((p * (w * inv_n)[:, None]).to(torch.bfloat16))
                return loss

            T._ce_chunk = j_chunk
            T._ce_chunk_c = j_chunk
            _ = orig_c

    D = args.hidden
    hd = D // 4
    c = dict(
        M.CONFIG,
        vocab=args.vocab, hidden=D, inter=max(32, (D * 21 // 16) // 32 * 32),
        layers=6, loop_start=2, loop_end=4, loop_num_passes=3, n_layers_per_attn_res_block=2,
        heads=4, kv_heads=2, head_dim=hd, d_rel=8, qk_l2_clip_threshold=2.0 * math.sqrt(hd),
        loop_gate_rank=8, seq_len=args.tokens // 2, sliding_window_size=16, rel_extent=16,
    )
    torch.manual_seed(0)
    model = M.Inkling2Mini(c).to(args.device)
    model.init_weights(0)
    opt = T.MuonH(model)
    opt.adam = torch.optim.Adam(opt.adam_params, lr=0.0, betas=(opt.b1, opt.b2), eps=opt.eps, weight_decay=0.0)
    gW = torch.empty_like(model.lm_head.weight, dtype=torch.bfloat16)

    g_b = torch.Generator().manual_seed(1337)
    ranks = torch.arange(1, args.vocab + 1, dtype=torch.float32, device=args.device)
    perm = torch.randperm(args.vocab, generator=g_b).to(args.device)
    bias = -1.05 * torch.log(ranks[perm])
    bias = bias - bias.mean()

    g = torch.Generator().manual_seed(56)
    losses = []
    for step in range(args.steps):
        ids = torch.randint(1, args.vocab, (2, args.tokens // 2), generator=g).to(args.device)
        ids[0, args.tokens // 4] = 0
        cu, mx = M.doc_boundaries(ids)
        flat = ids.flatten()
        tgt = torch.roll(flat, -1)
        w = torch.where(torch.rand(args.tokens, generator=g) < 0.65, torch.rand(args.tokens, generator=g) + 0.2, torch.zeros(args.tokens)).to(args.device, torch.float32)
        w[args.tokens // 2 - 1] = 0.0
        w[-1] = 0.0

        for p in model.parameters():
            p.grad = None
        h = model.hidden(flat, cu.to(args.device), mx, num_passes=(2 if step % 2 else 3))
        if head_mode is None:
            loss = T.ChunkedCE.apply(h, model.lm_head.weight, tgt, w, args.ce_chunk, gW)
        else:
            loss = T.ChunkedCE.apply(h, model.lm_head.weight, tgt, w, args.ce_chunk, gW, bias, head_mode)
        loss.backward()
        model.lm_head.weight.grad = gW.float()
        opt.step(0.01, 0.004, lambda _grp: None)
        losses.append(loss.item())

    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return dict(losses=losses, sd=sd)


def check_all(args, interp: bool) -> bool:
    os.environ["TRITON_INTERPRET"] = "1" if interp else "0"
    label = "TRITON_INTERPRET=1 (@triton.jit)" if interp else f"{args.device} exact path"
    ok_all = True
    for hm in (None, "tanh30", "asym23"):
        hm_label = "stock_6arg" if hm is None else f"sr51_{hm}_8arg"
        res = {a: run_arm(a, hm, args) for a in ("ref", "softcap_ce", "jitter")}
        n_diff = sum(not torch.equal(res["softcap_ce"]["sd"][k], res["ref"]["sd"][k]) for k in res["ref"]["sd"])
        max_p = max((res["softcap_ce"]["sd"][k].float() - res["ref"]["sd"][k].float()).abs().max().item() for k in res["ref"]["sd"])
        jit_p = max((res["jitter"]["sd"][k].float() - res["ref"]["sd"][k].float()).abs().max().item() for k in res["ref"]["sd"])
        max_l = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(res["softcap_ce"]["losses"], res["ref"]["losses"]))
        jit_l = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(res["jitter"]["losses"], res["ref"]["losses"]))
        if not interp and args.device == "cpu":
            ok = (n_diff == 0) and (max_l <= 1e-7)
        else:
            ok = (max_l <= max(jit_l * 5.0, 2e-2)) and (max_p <= max(jit_p * 5.0, 5e-2))
        print(
            f"[{label}] {hm_label:18s} | {'PASS' if ok else 'FAIL'} | "
            f"diff_tensors={n_diff}/{len(res['ref']['sd'])} max_param={max_p:.2e} (jit={jit_p:.2e}) "
            f"max_loss_rel={max_l:.2e} (jit={jit_l:.2e}) end={res['softcap_ce']['losses'][-1]:.4f}/{res['ref']['losses'][-1]:.4f}",
            flush=True,
        )
        ok_all &= ok
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=513)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--ce-chunk", type=int, default=17)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--single-mode", action="store_true")
    args = ap.parse_args()

    cur_interp = os.environ.get("TRITON_INTERPRET") == "1"
    ok = check_all(args, cur_interp)
    if args.device == "cpu" and not args.single_mode and not cur_interp:
        env = dict(os.environ, TRITON_INTERPRET="1")
        cmd = [
            sys.executable, "-IB", os.path.abspath(__file__),
            "--model-dir", args.model_dir, "--device", "cpu",
            "--hidden", "32", "--vocab", "513", "--tokens", "32", "--ce-chunk", "11",
            "--steps", "4", "--single-mode",
        ]
        rc = subprocess.run(cmd, env=env).returncode
        ok = ok and (rc == 0)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
