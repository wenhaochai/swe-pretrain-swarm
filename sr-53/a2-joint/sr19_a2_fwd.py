"""sr-19 A2 Part C plug-in: registers zero-spill SM90a `_band_fwd` candidates (`sr19_attn_fwd128`) with sr-53's
shared A2 harness through `inkling_attn_fused.register_a2_candidate("fwd", ...)`.
`_gl_check` activates them only at `head_dim == 128` when `InklingAttnFused.GL_FWD_A2` is True, verifies each against
`_band_fwd_v3` on first use (`GL_TOL = (2e-2, 1e-1)`), and locks the fastest.
Import once in `train.py` (`import sr19_a2_fwd  # noqa: F401`) after `inkling_attn_fused`."""
from __future__ import annotations

import torch

import inkling_attn_fused as IAF
import sr19_attn_fwd128 as _S19


def _make_fwd_cand(name: str, fn_name: str):
    def _run(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext):
        if q.shape[-1] != 128 or r.shape[-1] != 16:
            raise ValueError("sr19 fwd requires HD == 128 and DR == 16")
        if q.shape[1] % k.shape[1] != 0:
            raise ValueError("sr19 fwd requires H % KV == 0")
        fn = getattr(_S19, fn_name)
        return fn(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, IAF._block_bounds)

    _run.__name__ = _run.__qualname__ = "_band_fwd_" + name
    return _run


CANDIDATES = {
    "sr19_tf_fast": "launch_fwd_sr19_tf_fast",
    "sr19_tma_fast": "launch_fwd_sr19_tma_fast",
    "sr19_gqa4_bm16_w4": "launch_fwd_sr19_gqa4_bm16_w4",
    "sr19_tma_gqa4_bm16_w4": "launch_fwd_sr19_tma_gqa4_bm16_w4",
    "sr19_gqa4_bm32_w8": "launch_fwd_sr19_gqa4_bm32_w8",
    "sr19_tma_gqa4_bm32_w8": "launch_fwd_sr19_tma_gqa4_bm32_w8",
    "sr19_tma_ss_pipe_w4": "launch_fwd_sr19_tma_ss_pipe_w4",
    "sr19_tma_ss_pipe_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe_gqa4_w4",
    "sr19_tma_ss_pipe_thalf_w4": "launch_fwd_sr19_tma_ss_pipe_thalf_w4",
    "sr19_tma_ss_pipe_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4",
    "sr19_tma_ss_pipe_lag_gqa_w8": "launch_fwd_sr19_tma_ss_pipe_lag_gqa_w8",
}

if hasattr(IAF, "register_a2_candidate"):
    for _cname, _fn_name in CANDIDATES.items():
        IAF.register_a2_candidate("fwd", _cname, _make_fwd_cand(_cname, _fn_name))
