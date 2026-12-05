"""Area A2 Part A (`sr-53`, Wave 6/7) plug-in: registers zero-spill SM90a Hopper `op == "dq"` (`head_dim = 128`)
candidates with `inkling_attn_fused.register_a2_candidate("dq", ...)`.

`_gl_check` enables these ONLY when `InklingAttnFused.GL_DQ128` is True (`mode == "a2"`), leaving `gd_g1h128` (`gl2h`)
100% untouched for 4-arm ABBA parity/timing comparisons.

Wave 6/7 zero-spill (`0 B` stack, `STL=0, LDL=0`, `<= 105.05 KiB` SMEM = `2 CTAs/SM`) candidates:
  - `dq_w6_s264`: `_bwd_dq_kernel_2cta_tmap_w6` with bijective CTA-to-slot `DPS` indexing + L2-sized `264/132` slots
    (`33.0 MiB <= 50 MiB` H100 L2) + interior-tile mask skip (`IM = 1`).
  - `dq_w6_v4_s264`: adds 128-bit `.v4.f32` `DPS` atomics (`DPV = 1`) + overlapped Pass-2 `dr`/`dph` WGMMAs (`OV = 1`).
  - `dq_w6_ev_im_s264`: early `V[nn]` TMA prefetch (`EV = 1`, `8` WGMMAs ahead) + `IM = 1` + `OV = 1`.
  - `dq_w6_qshfl_k2v1`: `_bwd_dq_kernel_qshfl_k2v1` — zero Pass-1 SMEM traffic/barriers via warp-quad `shfl.sync`
    Toeplitz bias (`_qshfl_bias_clean`) + true double-buffered `k_smem[2, 64, 128]` (1 full tile ahead) + half-size
    `bf16` `d_smem[64, 128]` (`-50%` `view2.store` SMEM bytes + Hopper `ldmatrix.m8n8.x4.b16` for `dr`/`dph`).
"""
from __future__ import annotations

import torch
import triton

import inkling_attn_fused as IAF
import sr53_attn_dq128 as _GLDQ128
import sr53_attn_dq128_w6 as _W6


def _dq_w6_gqa1_fallback(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, n_slots: int):
    N, _, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 4
    kv_lo, _ = IAF._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb = _GLDQ128._make_dq_tma_descs(k, v, P, BN, rel_ext)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GLDQ128._bwd_dq_kernel_2cta_tma[(triton.cdiv(N, BM), KV)](
        q, desc_k, desc_v, r, desc_pb, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, n_slots,
        GQA=1, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, HP=1, NW=NW, num_warps=NW,
    )
    return dq, dr, dps.sum(0)


def _dq_w6_tmap_run(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
    ev: int, ov: int, im: int, dpv: int,
):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 128 or DR != 16 or H % KV != 0:
        raise ValueError("sr53 w6 dq requires HD == 128, DR == 16, H % KV == 0")
    gqa = H // KV
    n_slots = _W6.opt_n_slots(rel_ext)
    if gqa == 1:
        return _dq_w6_gqa1_fallback(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, n_slots)

    hp = 4 if (gqa % 4 == 0) else 2
    use_im = int(im) if (hp == 4 or is_sliding) else 0
    use_dpv = int(dpv) if (hp == 4 and is_sliding) else 0
    if hp == 2 and is_sliding and ev and use_im and use_dpv:
        use_dpv = 0

    BM, BN, NW = 64 // hp, 64, 4
    g_pack = gqa // hp
    kv_lo, _ = IAF._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb0, desc_pb1 = _GLDQ128._make_dq_tmap_descs(k, v, P, BM, BN, rel_ext)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    _W6._bwd_dq_kernel_2cta_tmap_w6[(triton.cdiv(N, BM) * g_pack, KV)](
        q, desc_k, desc_v, r, desc_pb0, desc_pb1, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, n_slots,
        GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, HP=hp, NW=NW,
        EV=int(ev), OV=int(ov), IM=use_im, DPV=use_dpv,
        num_warps=NW,
    )
    return dq, dr, dps.sum(0)


def _dq_w6_qshfl_k2v1(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 128 or DR != 16 or H % KV != 0:
        raise ValueError("dq_w6_qshfl_k2v1 requires HD == 128, DR == 16, H % KV == 0")
    gqa = H // KV
    n_slots = _W6.opt_n_slots(rel_ext)
    if gqa == 1:
        return _dq_w6_gqa1_fallback(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, n_slots)

    hp = 4 if (gqa % 4 == 0) else 2
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = gqa // hp
    kv_lo, _ = IAF._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb0, desc_pb1 = _GLDQ128._make_dq_tmap_descs(k, v, P, BM, BN, rel_ext)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    _W6._bwd_dq_kernel_qshfl_k2v1[(triton.cdiv(N, BM) * g_pack, KV)](
        q, desc_k, desc_v, r, desc_pb0, desc_pb1, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, n_slots,
        GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, HP=hp, NW=NW, DPV=0,
        num_warps=NW,
    )
    return dq, dr, dps.sum(0)


def _make_tmap_cand(name: str, ev: int, ov: int, im: int, dpv: int):
    def run(*args):
        return _dq_w6_tmap_run(*args, ev=ev, ov=ov, im=im, dpv=dpv)
    run.__name__ = run.__qualname__ = "_" + name
    return run


_dq_w6_qshfl_k2v1.__name__ = _dq_w6_qshfl_k2v1.__qualname__ = "_dq_w6_qshfl_k2v1"

CANDIDATES = [
    ("dq_w6_s264", _make_tmap_cand("dq_w6_s264", ev=0, ov=0, im=1, dpv=0)),
    ("dq_w6_v4_s264", _make_tmap_cand("dq_w6_v4_s264", ev=0, ov=1, im=0, dpv=1)),
    ("dq_w6_ev_im_s264", _make_tmap_cand("dq_w6_ev_im_s264", ev=1, ov=1, im=1, dpv=0)),
    ("dq_w6_qshfl_k2v1", _dq_w6_qshfl_k2v1),
]

if hasattr(IAF, "register_a2_candidate"):
    for _cname, _cfn in CANDIDATES:
        IAF.register_a2_candidate("dq", _cname, _cfn)
