"""sr-19 A2 coordinated Wave-9 dkv plug-in (UNSMOKED STAGING — promote to sr-19/a2_dkv128_plugin only after H100 smoke ok=True per Rule 10).

Registers zero-spill 2-CTA/SM 2D-TMA SM90a `_band_bwd` `dkv` candidates (`sr19_attn_dkv128`) with sr-53's shared A2
harness through `inkling_attn_fused.register_a2_candidate("dkv", ...)`.
`_gl_check` activates them only at `head_dim == 128` when `InklingAttnFused.GL_DKV_A2` is True, verifies each against
`_dkv_v3` on first use (`GL_TOL = (2e-2, 1e-1)`), and locks the fastest.
Import once in `train.py` (`import sr19_a2_dkv  # noqa: F401`) after `inkling_attn_fused`."""
from __future__ import annotations

import inkling_attn_fused as IAF
import sr19_attn_dkv128 as _S19_DKV


def _make_dkv_cand(name: str, pipe2: bool, pack_ld: bool):
    def _run(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
        if q.shape[-1] != 128 or r.shape[-1] != 16:
            raise ValueError("sr19 dkv requires HD == 128 and DR == 16")
        if q.shape[1] % k.shape[1] != 0 or (q.shape[1] // k.shape[1]) not in (1, 2, 4, 8):
            raise ValueError("sr19 dkv requires GQA in (1, 2, 4, 8)")
        _, q_hi = IAF._block_bounds(doc_start, doc_end, q.shape[0], is_sliding, window, 32, 64)
        return _S19_DKV.run_sr19_dkv(do, q, k, v, r, P, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext,
                                     pipe2=pipe2, pack_ld=pack_ld)

    _run.__name__ = _run.__qualname__ = "_dkv_" + name
    return _run


CANDIDATES = {
    "sr19_dkv_ov": (False, False),
    "sr19_dkv_ov_pipe2": (True, False),
    "sr19_dkv_ov_pipe2_pk": (True, True),
}

if hasattr(IAF, "register_a2_candidate"):
    for _cname, (_p2, _pk) in CANDIDATES.items():
        IAF.register_a2_candidate("dkv", _cname, _make_dkv_cand(_cname, _p2, _pk))
