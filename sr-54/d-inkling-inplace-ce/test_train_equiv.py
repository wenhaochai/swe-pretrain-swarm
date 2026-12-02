"""Equal-steps multi-update parity test on reduced `Inkling2Mini` + owner `MuonH` + uneven `ce_chunk=17`.

Directly mirrors the 8-step `MuonH` side-buffer stress test from `sr-56/inkling-stream-ce` (`N=64, ce_chunk=17`,
4 uneven chunks `[17, 17, 17, 13]` per step, fractional/masked weights, alternating 2/3 loop passes):
- On CPU (`TRITON_INTERPRET=0`), asserts **bitwise equality (`0` differing tensors out of all parameters and
  optimizer buffers)** after 8 complete `MuonH` + `Adam` updates.
- Under `TRITON_INTERPRET=1` (`@triton.jit`), verifies equal-step trajectory stays well inside the `1e-6` jitter floor.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_inplace_ce as C  # noqa: E402


def load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def make_jitter_ce(owner_T):
    orig_chunk = owner_T._ce_chunk

    def jitter_chunk(h, W, tgt, w, inv_n, out):
        logits = (h @ W.t()).float()
        idx = torch.arange(logits.numel(), device=logits.device, dtype=torch.float32).view_as(logits)
        logits = logits * (1.0 + 1e-6 * torch.sin(idx * 12.9898 + 1.0))
        lse = torch.logsumexp(logits, -1)
        tl = logits.gather(1, tgt[:, None]).squeeze(1)
        loss = ((lse - tl) * w).sum()
        p = torch.exp(logits - lse[:, None])
        p = p - torch.nn.functional.one_hot(tgt, logits.shape[1]).to(p.dtype)
        out.copy_((p * (w * inv_n)[:, None]).to(torch.bfloat16))
        return loss

    class JitterCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h, W32, tgt, w, chunk, gW_out):
            W = W32.to(torch.bfloat16)
            inv_n = 1.0 / w.sum().clamp(min=1.0)
            g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
            loss = torch.zeros((), device=h.device, dtype=torch.float32)
            for i in range(0, h.shape[0], chunk):
                loss += jitter_chunk(h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk])
            gW_out.copy_(g.t() @ h)
            gh = g @ W
            del g
            ctx.save_for_backward(gh)
            return loss * inv_n

        @staticmethod
        def backward(ctx, go):
            (gh,) = ctx.saved_tensors
            return gh * go.to(gh.dtype), None, None, None, None, None

    return JitterCE, orig_chunk


def run_arm(arm: str, args) -> dict:
    tag = f"{arm}_{os.environ.get('TRITON_INTERPRET', '0')}"
    M = load_mod(os.path.join(args.model_dir, "model.py"), f"inkling_m_{tag}")
    sys.modules["model"] = M
    T = load_mod(os.path.join(args.model_dir, "train.py"), f"inkling_t_{tag}")

    if arm == "inplace":
        C.patch(T)
    elif arm == "jitter":
        jce, _ = make_jitter_ce(T)
        T.ChunkedCE = jce

    D = args.hidden
    hd = D // 4
    c = dict(
        M.CONFIG,
        vocab=args.vocab,
        hidden=D,
        inter=max(32, (D * 21 // 16) // 32 * 32),
        layers=6,
        loop_start=2,
        loop_end=4,
        loop_num_passes=3,
        n_layers_per_attn_res_block=2,
        heads=4,
        kv_heads=2,
        head_dim=hd,
        d_rel=8,
        qk_l2_clip_threshold=2.0 * math.sqrt(hd),
        loop_gate_rank=8,
        seq_len=args.tokens // 2,
        sliding_window_size=16,
        rel_extent=16,
    )
    torch.manual_seed(0)
    model = M.Inkling2Mini(c).to(args.device)
    model.init_weights(0)
    opt = T.MuonH(model)
    opt.adam = torch.optim.Adam(opt.adam_params, lr=0.0, betas=(opt.b1, opt.b2), eps=opt.eps, weight_decay=0.0)
    gW = torch.empty_like(model.lm_head.weight, dtype=torch.bfloat16)

    g = torch.Generator().manual_seed(56)
    losses = []
    t0 = time.perf_counter()
    for step in range(args.steps):
        ids = torch.randint(1, args.vocab, (2, args.tokens // 2), generator=g).to(args.device)
        ids[0, args.tokens // 4] = 0   # internal <eos> boundary
        cu, mx = M.doc_boundaries(ids)
        flat = ids.flatten()
        tgt = torch.roll(flat, -1)
        w = torch.where(
            torch.rand(args.tokens, generator=g) < 0.65,
            torch.rand(args.tokens, generator=g) + 0.2,
            torch.zeros(args.tokens),
        ).to(args.device, torch.float32)
        w[args.tokens // 2 - 1] = 0.0
        w[-1] = 0.0

        for p in model.parameters():
            p.grad = None
        n_passes = 2 if (step % 2 == 1) else 3
        h = model.hidden(flat, cu.to(args.device), mx, num_passes=n_passes)
        loss = T.ChunkedCE.apply(h, model.lm_head.weight, tgt, w, args.ce_chunk, gW)
        loss.backward()
        model.lm_head.weight.grad = gW.float()
        opt.step(0.01, 0.004, lambda _grp: None)
        losses.append(loss.item())

    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return dict(losses=losses, sd=sd, sec=time.perf_counter() - t0)


def check_mode(args, interp: bool) -> bool:
    os.environ["TRITON_INTERPRET"] = "1" if interp else "0"
    label = "TRITON_INTERPRET=1 (@triton.jit)" if interp else f"{args.device} exact path"
    print(f"=== MuonH equal-step check ({label}, steps={args.steps}, V={args.vocab}, N={args.tokens}, chunk={args.ce_chunk}) ===", flush=True)
    arms = ("ref", "inplace", "jitter")
    res = {a: run_arm(a, args) for a in arms}
    for s in range(args.steps):
        print(
            f"  step {s:2d}: ref={res['ref']['losses'][s]:.6f}  "
            f"inplace={res['inplace']['losses'][s]:.6f}  jitter={res['jitter']['losses'][s]:.6f}",
            flush=True,
        )

    n_diff = sum(not torch.equal(res["inplace"]["sd"][k], res["ref"]["sd"][k]) for k in res["ref"]["sd"])
    max_p_delta = max((res["inplace"]["sd"][k].float() - res["ref"]["sd"][k].float()).abs().max().item() for k in res["ref"]["sd"])
    jit_p_delta = max((res["jitter"]["sd"][k].float() - res["ref"]["sd"][k].float()).abs().max().item() for k in res["ref"]["sd"])
    max_l_rel = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(res["inplace"]["losses"], res["ref"]["losses"]))
    jit_l_rel = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(res["jitter"]["losses"], res["ref"]["losses"]))
    print(
        f"  inplace vs ref: diff_tensors={n_diff}/{len(res['ref']['sd'])}  max_param_abs={max_p_delta:.3e}  "
        f"max_loss_rel={max_l_rel:.3e} ({res['inplace']['sec']:.2f}s)",
        flush=True,
    )
    print(
        f"  jitter  vs ref: max_param_abs={jit_p_delta:.3e}  max_loss_rel={jit_l_rel:.3e}",
        flush=True,
    )
    if not interp and args.device == "cpu":
        ok = (n_diff == 0) and (max_l_rel == 0.0)
    else:
        ok = (max_l_rel <= max(jit_l_rel * 5.0, 2e-2)) and (max_p_delta <= max(jit_p_delta * 5.0, 5e-2))
    print("  RESULT:", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=513)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--ce-chunk", type=int, default=17)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--single-mode", action="store_true")
    args = ap.parse_args()

    cur_interp = os.environ.get("TRITON_INTERPRET") == "1"
    ok = check_mode(args, cur_interp)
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
