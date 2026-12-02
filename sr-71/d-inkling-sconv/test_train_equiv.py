"""Equal-steps training test: a reduced Inkling 2 Mini (12 layers, so the 2 full-attention layers and their dynamic K/V
convs are visited 4 times per forward) trained with the owner's `dynamic_sconv` and with inkling_sconv's custom op from
the same seed and batches must give the same loss at every step, within the bf16 noise floor.

Three arms from the same init and batches (sr-72/d-inkling-attn's protocol):
  ref     the owner's dynamic_sconv
  fused   inkling_sconv.dynamic_sconv
  jitter  the owner's conv with a 1e-6 relative perturbation of its FP32 output before the bf16 cast (noise floor)

CPU:  python3 test_train_equiv.py
CUDA: python3 test_train_equiv.py --device cuda --hidden 512 --tokens 8192 --window 1024 --steps 20 --compile
Random ids, not /data: the check is numerical, not a quality claim.
"""
import argparse
import importlib.util
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_sconv  # noqa: E402


def load_model_module(model_dir):
    spec = importlib.util.spec_from_file_location("inkling_model_equiv", os.path.join(model_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m   # Dynamo resolves globals of compiled functions through sys.modules
    spec.loader.exec_module(m)
    return m


OWNER = {}


def jitter_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    y = OWNER["fn"](x.float(), dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)   # FP32 conv output
    g = torch.Generator(device="cpu").manual_seed(x.numel())
    return (y * (1 + 1e-6 * torch.randn(y.shape, generator=g).to(y.device))).to(x.dtype)


ARMS = {"ref": lambda *a: OWNER["fn"](*a), "fused": inkling_sconv.dynamic_sconv, "jitter": jitter_sconv}


def train(M, arm, a):
    M.dynamic_sconv = ARMS[arm]
    if a.compile:
        torch._dynamo.reset()
        M.compile_blocks()
    D = a.hidden
    hd = 64 if D >= 256 else D // 4
    heads = max(2, (D // hd) // 3 * 3) if D >= 256 else 2
    c = dict(M.CONFIG, vocab=a.vocab, hidden=D, inter=max(32, (D * 21 // 16) // 32 * 32), heads=heads,
             kv_heads=max(1, heads // 3), head_dim=hd, qk_l2_clip_threshold=2 * hd ** 0.5,
             loop_gate_rank=max(8, D // 32), seq_len=a.tokens, sliding_window_size=a.window, rel_extent=a.window)
    torch.manual_seed(0)
    model = M.Inkling2Mini(c).to(a.device)
    model.init_weights(0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(1)
    losses, g0 = [], None
    t0 = time.time()
    for _ in range(a.steps):
        ids = torch.randint(0, a.vocab // 8, (a.tokens + 1,), generator=g)
        ids = (ids * 8 + torch.arange(a.tokens + 1) % 8).to(a.device)   # learnable structure: id % 8 = position % 8
        cu = torch.tensor([0, a.tokens // 3, a.tokens], dtype=torch.int32, device=a.device)   # two documents
        h = model.hidden(ids[:-1], cu)
        loss = F.cross_entropy(model.lm_head(h.float()).float(), ids[1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if g0 is None:
            g0 = torch.cat([p.grad.flatten().float().cpu() for p in model.parameters() if p.grad is not None])
        opt.step()
        losses.append(loss.item())
    if a.device == "cuda":
        torch.cuda.synchronize()
    q = max(b.v_sconv_static.norm().item() for b in model.layers if not b.is_sliding)
    return losses, time.time() - t0, q, g0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--compile", action="store_true", help="compile_blocks() per arm (CUDA: the H100 code path)")
    a = ap.parse_args()
    M = load_model_module(a.model_dir)
    OWNER["fn"] = M.dynamic_sconv
    res = {arm: train(M, arm, a) for arm in ("ref", "fused", "jitter")}
    ref = res["ref"][0]
    for i in range(a.steps):
        print(f"step {i}: " + " ".join(f"{arm} {res[arm][0][i]:.6f}" for arm in res))
    for arm in ("fused", "jitter"):
        g, gr = res[arm][3], res["ref"][3]
        cos = torch.nn.functional.cosine_similarity(g, gr, dim=0).item()
        print(f"step-0 grad vs ref: {arm} cosine {cos:.6f} rel err {((g - gr).norm() / gr.norm()).item():.2e}")
    gap = {arm: max(abs(x - r) / abs(r) for r, x in zip(ref, res[arm][0])) for arm in ("fused", "jitter")}
    print(f"max |full-layer V static taps| after training {res['ref'][2]:.3f}")
    print(f"TRAIN EQUIV D={a.hidden} N={a.tokens} steps={a.steps}: max rel loss gap vs ref fused {gap['fused']:.2e}, "
          f"jitter control {gap['jitter']:.2e}; seconds ref {res['ref'][1]:.1f} fused {res['fused'][1]:.1f}")


if __name__ == "__main__":
    main()
