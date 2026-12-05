"""Area A2 Part A (`sr-53`, Wave 6/8) plug-in: registers zero-spill SM90a Hopper `op == "dq"` (`head_dim = 128`)
candidates with `inkling_attn_fused.register_a2_candidate("dq", ...)`.

Aligned with `@nanotb-host` `#8ed854e` `#32` review notes:
  - Every candidate explicitly validates `HD == 128`, `DR == 16`, `H % KV == 0`, and `GQA % 2 == 0`, raising `ValueError`
    visibly on unsupported `GQA == 1` shapes instead of silently dispatching a different kernel.
  - Registers Wave-6 (`dq_w6_s264`, `dq_w6_v4_s264`, `dq_w6_ev_im_s264`, `dq_w6_qshfl_k2v1`) AND Wave-8
    (`dq_w8_qshfl_ss_k2v2`: `111.05-112.05 KiB <= 113.50 KiB` `2 CTAs/SM`, `0 B` spill across all 4 `sm_90a` builds,
    `0 x LDS.U16`, `0 x STS.U16`, `0 x dr LDS`, full `k2v2` double-buffering, 4-tile aligned full-attn Loop 1/2 split,
    and `STG.E.128` epilogue).
"""
from __future__ import annotations

import torch
import triton

import inkling_attn_fused as IAF
import sr53_attn_dq128 as _GLDQ128
import sr53_attn_dq128_w6 as _W6


def _check_even_gqa(q, k, r, name: str) -> int:
    _, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 128 or DR != 16 or H % KV != 0 or (H // KV) % 2 != 0:
        raise ValueError(f"{name} requires HD==128, DR==16, H%KV==0, and even GQA (got H={H}, KV={KV}, HD={HD}, DR={DR})")
    return H // KV


def _dq_w6_tmap_run(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
    ev: int, ov: int, im: int, dpv: int, name: str = "dq_w6_tmap",
):
    gqa = _check_even_gqa(q, k, r, name)
    N, _, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    n_slots = _W6.opt_n_slots(rel_ext)

    hp = 4 if (gqa % 4 == 0) else 2
    use_im = int(im) if (hp == 4 or is_sliding) else 0
    use_dpv = int(dpv) if (hp == 4 and is_sliding) else 0
    if hp == 2 and is_sliding and ev and use_im and use_dpv:
        use_dpv = 0

    if do.stride() != q.stride():
        do = do.contiguous()
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = gqa // hp
    kv_lo, _ = IAF._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb0, desc_pb1 = _GLDQ128._make_dq_tmap_descs(k, v, P, BM, BN, rel_ext)
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dr = torch.empty(r.shape, dtype=r.dtype, device=r.device)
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
    gqa = _check_even_gqa(q, k, r, "dq_w6_qshfl_k2v1")
    N, _, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    n_slots = _W6.opt_n_slots(rel_ext)

    if do.stride() != q.stride():
        do = do.contiguous()
    hp = 4 if (gqa % 4 == 0) else 2
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = gqa // hp
    kv_lo, _ = IAF._block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb0, desc_pb1 = _GLDQ128._make_dq_tmap_descs(k, v, P, BM, BN, rel_ext)
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dr = torch.empty(r.shape, dtype=r.dtype, device=r.device)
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


def _dq_w8_qshfl_ss_k2v2(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _W6.launch_dq_sr53_qshfl_ss_k2v2(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, IAF._block_bounds
    )


def _dq_w9_qshfl_ss_fdp(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _W6.launch_dq_sr53_qshfl_ss_fdp(
        do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, IAF._block_bounds
    )


def _make_tmap_cand(name: str, ev: int, ov: int, im: int, dpv: int):
    def run(*args):
        return _dq_w6_tmap_run(*args, ev=ev, ov=ov, im=im, dpv=dpv, name=name)
    run.__name__ = run.__qualname__ = "_" + name
    return run


_dq_w6_qshfl_k2v1.__name__ = _dq_w6_qshfl_k2v1.__qualname__ = "_dq_w6_qshfl_k2v1"
_dq_w8_qshfl_ss_k2v2.__name__ = _dq_w8_qshfl_ss_k2v2.__qualname__ = "_dq_w8_qshfl_ss_k2v2"
_dq_w9_qshfl_ss_fdp.__name__ = _dq_w9_qshfl_ss_fdp.__qualname__ = "_dq_w9_qshfl_ss_fdp"

CANDIDATES = [
    ("dq_w6_s264", _make_tmap_cand("dq_w6_s264", ev=0, ov=0, im=1, dpv=0)),
    ("dq_w6_v4_s264", _make_tmap_cand("dq_w6_v4_s264", ev=0, ov=1, im=0, dpv=1)),
    ("dq_w6_ev_im_s264", _make_tmap_cand("dq_w6_ev_im_s264", ev=1, ov=1, im=1, dpv=0)),
    ("dq_w6_qshfl_k2v1", _dq_w6_qshfl_k2v1),
    ("dq_w8_qshfl_ss_k2v2", _dq_w8_qshfl_ss_k2v2),
    ("dq_w9_qshfl_ss_fdp", _dq_w9_qshfl_ss_fdp),
]

if hasattr(IAF, "register_a2_candidate"):
    for _cname, _cfn in CANDIDATES:
        IAF.register_a2_candidate("dq", _cname, _cfn)
