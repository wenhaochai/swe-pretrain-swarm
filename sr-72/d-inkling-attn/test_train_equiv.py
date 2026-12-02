"""Equal-steps check: a tiny Inkling 2 Mini trained with inkling_attn_fused vs the fp32 reference attention.

Same init, same batches, Adam, a few steps; prints the loss trace of both runs and the max relative gap.
CPU: run with TRITON_INTERPRET=1 (fused kernels get fp32 q/k/v/rel_states, since the interpreter's bf16 tl.dot is
broken; the reference also computes in fp32). GPU: the fused path runs in bf16 against the reference Triton kernel.
"jitter" is the CPU noise-floor control: the reference with a 1e-6 relative perturbation of its output.
On GPU that perturbation vanishes under bf16 rounding, so the GPU test instead measures every kernel against "exact"
(the fp32 PyTorch reference): fused passes if it is no farther from exact than the stock Triton kernel.
Batches are a copy task (each doc is a random half followed by its repeat), so the loss can only fall through attention.
"""
import sys, os, builtins, copy, torch, torch.nn.functional as F
if os.environ.get("TRITON_INTERPRET") == "1":
    import numpy as np
    import triton.runtime.interpreter as _ti

    class _Int(builtins.int):
        def __new__(cls, x=0, *a):
            if isinstance(x, np.ndarray):
                x = x.reshape(-1)[0]
            return builtins.int(x, *a)
    _ti.int = _Int
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import inkling_ref as IR
except ImportError:
    import importlib.util
    _spec = importlib.util.spec_from_file_location("inkling_ref", "/opt/start/arch/inkling_2_mini/model.py")
    IR = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(IR)
from inkling_attn_fused import inkling_attn_fused

_REF = IR.inkling_attn_ref
_TRITON_REF = IR._InklingTritonAttn


def _fused_cpu(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext):
    idx = torch.arange(q.shape[0], device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    ds, de = cu_seqlens[seg].contiguous(), cu_seqlens[seg + 1].contiguous()
    o = inkling_attn_fused(q.float(), k.float(), v.float(), rel_states.float(), rel_proj_w, sinks, ds, de,
                           is_sliding, window, rel_ext)
    return o.to(q.dtype)


def _ref_jitter(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext):
    # control: reference attention with a 1e-6 relative fp32 perturbation before the bf16 cast (rounding noise floor)
    o = _REF(q.float(), k.float(), v.float(), rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext)
    return (o * (1 + 1e-6 * torch.randn_like(o))).to(q.dtype)


class _FusedGPU:
    apply = staticmethod(inkling_attn_fused)


class _FusedB32GPU:
    @staticmethod
    def apply(*a):
        A = sys.modules["inkling_attn_fused"].InklingAttnFused
        saved, A.BWD_TILE = A.BWD_TILE, (32, 32, 4, 2)
        try:
            return inkling_attn_fused(*a)
        finally:
            A.BWD_TILE = saved


class _ExactGPU:
    @staticmethod
    def apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext):
        cu = torch.unique(torch.cat([doc_start, doc_end])).to(torch.int32)
        o = _REF(q.float(), k.float(), v.float(), rel_states.float(), rel_proj_w, sinks, cu, is_sliding, window, rel_ext)
        return o.to(q.dtype)


class _JitterGPU:
    @staticmethod
    def apply(*a):
        o = _TRITON_REF.apply(*a).float()
        return (o * (1 + 1e-6 * torch.randn_like(o))).to(a[0].dtype)


def run(mode, steps, dev, seed=0):
    c = dict(IR.CONFIG, vocab=512, hidden=64, inter=96, layers=6, heads=4, kv_heads=2, head_dim=16,
             sliding_window_size=96, rel_extent=64, loop_start=3, loop_end=6, loop_num_passes=2, seq_len=256)
    if dev == "cpu":
        IR.inkling_attn_ref = {"ref": _REF, "fused": _fused_cpu, "jitter": _ref_jitter}[mode]
    else:
        IR._InklingTritonAttn = {"ref": _TRITON_REF, "stock": _TRITON_REF, "stock_rerun": _TRITON_REF, "fused": _FusedGPU,
                                 "fused_b32": _FusedB32GPU, "jitter": _JitterGPU, "exact": _ExactGPU}[mode]
    torch.manual_seed(seed)
    model = IR.Inkling2Mini(c).to(dev)
    model.init_weights(seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed + 1)
    B, T = 2, c["seq_len"]
    losses, grads0 = [], None
    for step in range(steps):
        cuts = sorted(set([0, T] + torch.randint(1, B * T, (3,), generator=g).tolist())) + [B * T]
        parts = []
        for a, b in zip(cuts[:-1], cuts[1:]):   # copy task: random first half, then its repeat
            half = torch.randint(0, c["vocab"], ((b - a + 1) // 2,), generator=g)
            parts.append(torch.cat([half, half])[: b - a])
        ids = torch.cat(parts).to(dev)
        cu = torch.tensor(cuts, dtype=torch.int32, device=dev)
        h = model.hidden(ids, cu)
        lg = h.float() @ model.lm_head.weight.float().t()
        loss = F.cross_entropy(lg[:-1], ids[1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 0:
            grads0 = torch.cat([p.grad.float().flatten() for p in model.parameters() if p.grad is not None])
        opt.step()
        losses.append(loss.item())
    IR.inkling_attn_ref, IR._InklingTritonAttn = _REF, _TRITON_REF
    return losses, grads0


if __name__ == "__main__":
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    dev = "cpu" if interp or not torch.cuda.is_available() else "cuda"
    steps = int(os.environ.get("STEPS", "6"))
    modes = ("ref", "fused", "jitter") if dev == "cpu" else ("exact", "stock", "stock_rerun", "fused", "fused_b32")
    res = {m: run(m, steps, dev) for m in modes}
    base = modes[0]
    a, ga = res[base]
    for i in range(steps):
        print(f"step {i}: " + " ".join(f"{m} {res[m][0][i]:.6f}" for m in modes))
    stat = {}
    for m in modes[1:]:
        b, gb = res[m]
        gap = max(abs(x - y) / abs(x) for x, y in zip(a, b))
        cos = F.cosine_similarity(ga, gb, dim=0).item()
        grel = ((ga - gb).norm() / ga.norm()).item()
        stat[m] = (gap, cos, grel)
        print(f"[train_equiv] dev={dev} {m} vs {base}: max_rel_loss_gap={gap:.2e} step0_grad_cos={cos:.6f} "
              f"step0_grad_rel_err={grel:.2e} loss_first_last={a[0]:.4f}->{a[-1]:.4f}/{b[0]:.4f}->{b[-1]:.4f}")
    if dev == "cpu":
        ok = all(v[1] > 0.999 for v in stat.values())
    else:   # fused must be no farther from exact fp32 than the stock bf16 Triton kernel (1.5x slack on the loss gap)
        ok = all(stat[m][2] <= 1.5 * stat["stock"][2] + 1e-6 and stat[m][0] <= 1.5 * stat["stock"][0] + 1e-6
                 for m in ("fused", "fused_b32"))
    print("PASS" if ok else "FAIL")
