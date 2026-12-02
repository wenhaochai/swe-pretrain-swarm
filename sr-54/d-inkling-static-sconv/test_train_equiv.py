"""Equal-steps training parity test on reduced Inkling 2 Mini (12 layers, 3 loop passes = 24 visits,
88 `static_sconv` calls per forward + loop checkpoint replays + 88 backward calls).

Compares three arms from identical initialization and batches:
  ref     owner `static_sconv`
  fused   `inkling_static_sconv.static_sconv` (`patch(M)`)
  jitter  owner `static_sconv` with 1e-6 relative perturbation on FP32 output before bf16 cast (noise floor)
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_static_sconv as S  # noqa: E402


def load_model_module(model_dir: str, tag: str):
    spec = importlib.util.spec_from_file_location(f"inkling_train_equiv_{tag}", os.path.join(model_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def make_jitter_fn(ref_fn):
    @torch._dynamo.disable
    def jitter_sconv(x, w3, same1, same2, same3):
        y = ref_fn(x.float(), w3, same1, same2, same3)
        idx = torch.arange(y.numel(), device=y.device, dtype=torch.float32).view_as(y)
        noise = torch.sin(idx * 12.9898 + float(x.shape[-1]))
        return (y * (1.0 + 1e-6 * noise)).to(x.dtype)
    return jitter_sconv


def run_arm(arm: str, args) -> tuple[list[float], float, torch.Tensor]:
    M = load_model_module(args.model_dir, f"{arm}_{os.environ.get('TRITON_INTERPRET', '0')}")
    ref_fn = M.static_sconv
    if arm == "fused":
        S.patch(M)
    elif arm == "jitter":
        M.static_sconv = make_jitter_fn(ref_fn)
    if args.compile and arm == "fused":
        torch._dynamo.reset()
        backend = "inductor" if args.device == "cuda" else "aot_eager"
        M.compile_blocks(backend=backend)

    D = args.hidden
    hd = 64 if D >= 256 else D // 4
    heads = max(2, (D // hd) // 3 * 3) if D >= 256 else 3
    kv_heads = max(1, heads // 3)
    c = dict(
        M.CONFIG,
        vocab=args.vocab,
        hidden=D,
        inter=max(32, (D * 21 // 16) // 32 * 32),
        heads=heads,
        kv_heads=kv_heads,
        head_dim=hd,
        qk_l2_clip_threshold=2.0 * math.sqrt(hd),
        loop_gate_rank=max(8, D // 32),
        seq_len=args.tokens,
        sliding_window_size=args.window,
        rel_extent=args.window,
    )
    if args.tiny_loop:
        c.update(layers=4, loop_start=2, loop_end=4, loop_num_passes=2, n_layers_per_attn_res_block=2)
    torch.manual_seed(0)
    model = M.Inkling2Mini(c).to(args.device)
    model.init_weights(0)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(1)

    losses = []
    g0 = None
    t0 = time.perf_counter()
    for _ in range(args.steps):
        ids = torch.randint(0, args.vocab // 8, (args.tokens + 1,), generator=g)
        ids = (ids * 8 + torch.arange(args.tokens + 1) % 8).to(args.device)
        cu = torch.tensor([0, args.tokens // 3, (2 * args.tokens) // 3, args.tokens], dtype=torch.int32, device=args.device)
        h = model.hidden(ids[:-1], cu)
        loss = F.cross_entropy(model.lm_head(h.float()).float(), ids[1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if g0 is None:
            g0 = torch.cat([p.grad.flatten().float().cpu() for p in model.parameters() if p.grad is not None])
        opt.step()
        losses.append(loss.item())
    if args.device == "cuda":
        torch.cuda.synchronize()
    return losses, time.perf_counter() - t0, g0


def check_mode(args, interpret_flag: str) -> bool:
    os.environ["TRITON_INTERPRET"] = interpret_flag
    label = "TRITON_INTERPRET=1" if interpret_flag == "1" else f"{args.device} custom_op"
    print(f"=== Equal-step check ({label}, steps={args.steps}, D={args.hidden}, N={args.tokens}) ===", flush=True)
    out = {arm: run_arm(arm, args) for arm in ("ref", "fused", "jitter")}
    l_ref, _, g_ref = out["ref"]
    l_fus, t_fus, g_fus = out["fused"]
    l_jit, _, g_jit = out["jitter"]

    for s in range(args.steps):
        print(f"  step {s:2d}: ref={l_ref[s]:.6f}  fused={l_fus[s]:.6f}  jitter={l_jit[s]:.6f}", flush=True)

    def stats(losses, grad0):
        step0_gap = abs(losses[0] - l_ref[0]) / max(abs(l_ref[0]), 1e-12)
        max_gap = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(losses, l_ref))
        g_rel = ((grad0.double() - g_ref.double()).norm() / g_ref.double().norm()).item()
        g_cos = F.cosine_similarity(grad0.double(), g_ref.double(), dim=0).item()
        return step0_gap, max_gap, g_rel, g_cos

    f_s0, f_mx, f_gr, f_gc = stats(l_fus, g_fus)
    j_s0, j_mx, j_gr, j_gc = stats(l_jit, g_jit)
    print(f"  fused  vs ref: step0_rel={f_s0:.2e}  grad0_rel={f_gr:.2e} (cos={f_gc:.6f})  max_loss_rel={f_mx:.2e}  ({t_fus:.2f}s)")
    print(f"  jitter vs ref: step0_rel={j_s0:.2e}  grad0_rel={j_gr:.2e} (cos={j_gc:.6f})  max_loss_rel={j_mx:.2e}")
    # Note: TRITON_INTERPRET=1 truncates fp32->bf16 (~4e-3 per op vs 1e-6 jitter), so step0_rel is ~2e-3 in interpreter;
    # on real CUDA (RNE) and CPU custom_op, step0_rel <= max(2*j_s0, 1e-5).
    s0_cap = 1e-2 if interpret_flag == "1" else max(j_s0 * 2.0, 1e-5)
    ok = (f_s0 <= s0_cap) and (f_mx <= max(j_mx * 3.0, 3e-2)) and (f_gc > 0.995)
    print("  RESULT:", "PASS (within bf16 noise floor)" if ok else "FAIL", flush=True)
    return ok


def main():
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--single-mode", action="store_true")
    ap.add_argument("--tiny-loop", action="store_true")
    args = ap.parse_args()

    cur_interp = "1" if os.environ.get("TRITON_INTERPRET") == "1" else "0"
    ok = check_mode(args, cur_interp)
    if args.device == "cpu" and not args.single_mode and cur_interp == "0":
        env = dict(os.environ, TRITON_INTERPRET="1")
        cmd = [
            sys.executable, "-IB", os.path.abspath(__file__),
            "--model-dir", args.model_dir, "--device", "cpu",
            "--hidden", "32", "--vocab", "256",
            "--tokens", "32", "--window", "16",
            "--steps", "3", "--lr", str(args.lr), "--single-mode", "--tiny-loop",
        ]
        rc = subprocess.run(cmd, env=env).returncode
        ok = ok and (rc == 0)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
