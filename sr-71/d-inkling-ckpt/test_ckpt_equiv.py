"""Equal-steps test for inkling_ckpt: a reduced Inkling 2 Mini (12 layers, 3 loop passes, so 18 checkpointed visits)
trained with the owner's loop checkpointing, with the split checkpoint and without checkpointing, from the same seed and
batches. The split checkpoint replays the same deterministic ops minus attention, so losses and grads must match the
owner's checkpointing exactly (CPU) or within kernel nondeterminism (CUDA). Also counts attention forwards per step.

CPU:  python3 test_ckpt_equiv.py
CUDA: python3 test_ckpt_equiv.py --device cuda --hidden 512 --tokens 8192 --window 1024 --steps 20 --compile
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
import inkling_ckpt  # noqa: E402


def load_model_module(model_dir, name="inkling_model_ckpt"):
    spec = importlib.util.spec_from_file_location(name, os.path.join(model_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m   # Dynamo resolves globals of compiled functions through sys.modules
    spec.loader.exec_module(m)
    return m


CALLS = {"attn": 0}


def count_attention(M):
    ref, tri = M.inkling_attn_ref, M._InklingTritonAttn.apply

    def ref_c(*a, **k):
        CALLS["attn"] += 1
        return ref(*a, **k)

    def tri_c(*a, **k):
        CALLS["attn"] += 1
        return tri(*a, **k)
    M.inkling_attn_ref, M._InklingTritonAttn.apply = ref_c, tri_c


def train(M, arm, a, owner_ckpt):
    M.grad_ckpt = owner_ckpt
    if arm == "split":
        inkling_ckpt.patch(M)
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
    with torch.no_grad():   # non-zero AttnRes queries and taps, so every path carries signal from step 0
        for n, p in model.named_parameters():
            if "query" in n or "queries" in n:
                p.normal_(0, 0.5)
    model.c["checkpoint_loop"] = arm != "none"
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(1)
    losses, g0, calls, peak = [], None, [], 0.0
    t0 = time.time()
    for _ in range(a.steps):
        ids = torch.randint(0, a.vocab // 8, (a.tokens + 1,), generator=g)
        ids = (ids * 8 + torch.arange(a.tokens + 1) % 8).to(a.device)   # learnable structure: id % 8 = position % 8
        cu = torch.tensor([0, a.tokens // 3, a.tokens], dtype=torch.int32, device=a.device)   # two documents
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        CALLS["attn"] = 0
        h = model.hidden(ids[:-1], cu)
        loss = F.cross_entropy(model.lm_head(h.float()).float(), ids[1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        calls.append(CALLS["attn"])
        if a.device == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        if g0 is None:
            g0 = torch.cat([p.grad.flatten().float().cpu() for p in model.parameters() if p.grad is not None])
        opt.step()
        losses.append(loss.item())
    if a.device == "cuda":
        torch.cuda.synchronize()
    return dict(losses=losses, sec=time.time() - t0, g0=g0, calls=calls[-1], peak=peak)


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
    count_attention(M)
    owner_ckpt = M.grad_ckpt
    res = {arm: train(M, arm, a, owner_ckpt) for arm in ("owner", "split", "none")}
    for i in range(a.steps):
        print(f"step {i}: " + " ".join(f"{arm} {res[arm]['losses'][i]:.7f}" for arm in res))
    ref = res["owner"]
    out = []
    for arm in ("split", "none"):
        gap = max(abs(x - r) / abs(r) for r, x in zip(ref["losses"], res[arm]["losses"]))
        gerr = ((res[arm]["g0"] - ref["g0"]).norm() / ref["g0"].norm()).item()
        exact = res[arm]["losses"] == ref["losses"] and torch.equal(res[arm]["g0"], ref["g0"])
        out.append(f"{arm}: max rel loss gap {gap:.2e}, step-0 grad rel err {gerr:.2e}{' (bitwise)' if exact else ''}")
    print("attention forwards per step: " + ", ".join(f"{k} {v['calls']}" for k, v in res.items()))
    if a.device == "cuda":
        print("peak GiB: " + ", ".join(f"{k} {v['peak']:.2f}" for k, v in res.items()))
    print(f"CKPT EQUIV D={a.hidden} N={a.tokens} steps={a.steps} vs owner checkpointing: " + "; ".join(out)
          + f"; seconds owner {ref['sec']:.1f} split {res['split']['sec']:.1f} none {res['none']['sec']:.1f}")


if __name__ == "__main__":
    main()
