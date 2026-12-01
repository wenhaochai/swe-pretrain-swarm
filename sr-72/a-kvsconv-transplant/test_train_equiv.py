"""Equal-steps check: a tiny Inkling 2 Mini trained with inkling_attn_fused vs the fp32 reference attention.

Same init, same batches, Adam, a few steps; prints the loss trace of both runs and the max relative gap.
CPU: run with TRITON_INTERPRET=1 (fused kernels get fp32 q/k/v/rel_states, since the interpreter's bf16 tl.dot is
broken; the reference also computes in fp32). GPU: the fused path runs in bf16 against the reference Triton kernel.
"jitter" is the noise-floor control: the reference with a 1e-6 relative perturbation of its output.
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
        IR._InklingTritonAttn = {"ref": _TRITON_REF, "fused": _FusedGPU, "jitter": _JitterGPU}[mode]
    torch.manual_seed(seed)
    model = IR.Inkling2Mini(c).to(dev)
    model.init_weights(seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed + 1)
    B, T = 2, c["seq_len"]
    losses, grads0 = [], None
    for step in range(steps):
        ids = torch.randint(0, c["vocab"], (B * T,), generator=g).to(dev)
        cuts = sorted(set([0, T] + torch.randint(1, B * T, (3,), generator=g).tolist()))
        cu = torch.tensor(cuts + [B * T], dtype=torch.int32, device=dev)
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
    modes = ("ref", "fused", "jitter")
    res = {m: run(m, steps, dev) for m in modes}
    a, ga = res["ref"]
    for i in range(steps):
        print(f"step {i}: " + " ".join(f"{m} {res[m][0][i]:.6f}" for m in modes))
    ok = True
    for m in modes[1:]:
        b, gb = res[m]
        gap = max(abs(x - y) / abs(x) for x, y in zip(a, b))
        cos = F.cosine_similarity(ga, gb, dim=0).item()
        grel = ((ga - gb).norm() / ga.norm()).item()
        print(f"[train_equiv] dev={dev} {m} vs ref: max_rel_loss_gap={gap:.2e} step0_grad_cos={cos:.6f} step0_grad_rel_err={grel:.2e}")
        ok &= cos > 0.999
    print("PASS" if ok else "FAIL")
