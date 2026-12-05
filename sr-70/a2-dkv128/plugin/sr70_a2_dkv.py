"""sr-70 A2 Part B plug-in: registers the `_bwd_dkv_kernel_s70` dK / dV candidates (sr70_attn_dkv128) with sr-53's
shared harness through `inkling_attn_fused.register_a2_candidate("dkv", ...)`. `_gl_check` uses them only at
head_dim 128 with `GL_DKV_A2` on, checks each against v3 on the first call's inputs, and keeps the fastest.
Import once (train.py: `import sr70_a2_dkv`) after `inkling_attn_fused`."""
import torch
import triton

import inkling_attn_fused as IAF
import sr70_attn_dkv128 as _S70


def _dkv_s70(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, BM=32, NW=4,
             KVREG=False, PWH=True, TRIM=True, STG=2, PIPE=False, TW=4):
    # warps_per_cta=[NW, 1], BN = 16 * NW keys / CTA, BM-query tiles, KVREG: K / V as register A operands of the
    # S^T / dP^T wgmmas, PWH: one Pwin fetch per query block, TRIM: bias rows [64, 256) only at BN = 128,
    # STG: query-tile buffers, PIPE: dV / dK wgmmas overlap the next tile, TW: warps along LAGW of the bias tile
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BN = 16 * NW
    _, q_hi = IAF._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    _S70._bwd_dkv_kernel_s70[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, TW=TW, SKEWP=8, KVREG=KVREG, PWH=PWH,
        TLO=64 if (TRIM and BN == 128) else 0, STG=STG, PIPE=PIPE, num_warps=NW)
    return dk, dv


def _make(name, kw):
    # the s70 tiles assume DR == 16 (r / Pwin rows are one 32-byte swizzle row); for other DR `_gl_check` skips the
    # candidate through its per-candidate exception path. `__name__` is what `_gl_check` reports as the pick.
    def run(do, q, k, v, r, *rest):
        if r.shape[-1] != 16:
            raise ValueError("s70 dkv needs DR == 16")
        return _dkv_s70(do, q, k, v, r, *rest, **kw)
    run.__name__ = run.__qualname__ = "_dkv_" + name
    return run


# smoke job 15 (1.2B, N = 32K / 65K): s70_n4m32 1.94 / 3.68 ms vs dkv_w8 2.60 / 4.92 ms, err 0 vs v3
CANDIDATES = {
    "s70_n4m32": dict(BM=32, NW=4),
}

for _name, _kw in CANDIDATES.items():
    IAF.register_a2_candidate("dkv", _name, _make(_name, _kw))
