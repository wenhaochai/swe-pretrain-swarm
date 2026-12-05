"""sr-19 A2 Part C plug-in: registers zero-spill SM90a `_band_fwd` candidates (`sr19_attn_fwd128`) with sr-53's
shared A2 harness through `inkling_attn_fused.register_a2_candidate("fwd", ...)`.
`_gl_check` activates them only at `head_dim == 128` when `InklingAttnFused.GL_FWD_A2` is True, verifies each against
`_band_fwd_v3` on first use (`GL_TOL = (2e-2, 1e-1)`), and locks the fastest.
Import once in `train.py` (`import sr19_a2_fwd  # noqa: F401`) after `inkling_attn_fused`."""
from __future__ import annotations

import inspect

import inkling_attn_fused as IAF
import sr19_attn_fwd128 as _S19


def _make_fwd_cand(name: str, fn_name: str):
    fn = getattr(_S19, fn_name)
    accepts_need_lse = "need_lse" in inspect.signature(fn).parameters

    def _run(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
        if q.shape[-1] != 128 or r.shape[-1] != 16:
            raise ValueError("sr19 fwd requires HD == 128 and DR == 16")
        if q.shape[1] % k.shape[1] != 0:
            raise ValueError("sr19 fwd requires H % KV == 0")
        if accepts_need_lse:
            return fn(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, IAF._block_bounds,
                      need_lse=need_lse)
        return fn(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, IAF._block_bounds)

    _run.__name__ = _run.__qualname__ = "_band_fwd_" + name
    _run._supports_skip_lse = True
    return _run


ALL_CANDIDATES = {
    "sr19_tf_fast": "launch_fwd_sr19_tf_fast",
    "sr19_tma_fast": "launch_fwd_sr19_tma_fast",
    "sr19_gqa4_bm16_w4": "launch_fwd_sr19_gqa4_bm16_w4",
    "sr19_tma_gqa4_bm16_w4": "launch_fwd_sr19_tma_gqa4_bm16_w4",
    "sr19_gqa4_bm32_w8": "launch_fwd_sr19_gqa4_bm32_w8",
    "sr19_tma_gqa4_bm32_w8": "launch_fwd_sr19_tma_gqa4_bm32_w8",
    "sr19_tma_ss_pipe_w4": "launch_fwd_sr19_tma_ss_pipe_w4",
    "sr19_tma_ss_pipe_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe_gqa4_w4",
    "sr19_tma_ss_pipe_thalf_w4": "launch_fwd_sr19_tma_ss_pipe_thalf_w4",
    "sr19_tma_ss_pipe_thalf_ov_w4": "launch_fwd_sr19_tma_ss_pipe_thalf_ov_w4",
    "sr19_tma_ss_pipe_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4",
    "sr19_tma_ss_pipe_ov_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe_ov_lag80_gqa4_w4",
    "sr19_tma_ss_pipe4_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe4_lag80_gqa4_w4",
    "sr19_tma_ss_pipe4_ov_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe4_ov_lag80_gqa4_w4",
    "sr19_tma_ss_pipe_lag_gqa_w8": "launch_fwd_sr19_tma_ss_pipe_lag_gqa_w8",
    "sr19_ws12_lag96_gqa4": "launch_fwd_sr19_ws12_lag96_gqa4",
    "sr19_ws12_pipe_lag96_gqa4": "launch_fwd_sr19_ws12_pipe_lag96_gqa4",
}

# Locked from 8xH100 smoke job 17 (`f7147b9f...`), 200-step ABBA job 18 (`a193017b...`), and smoke job 20 (`95c6ccff...`, ok=True):
# - `sr19_tma_ss_pipe4_ov_lag80_gqa4_w4` (Wave-5 4-slot decoupled `K+PB` + 4-deep async `thi+tlo+qk+pv`/SFU `exp` overlap,
#   111.03 KiB -> 2 CTAs/SM, 0 B spill): #1 at 1.2B N=65K mixed (1.80 ms vs gl2h_tf 2.27 ms [1.261x, 4.71x vs v3]), #1 across
#   all 6 `torch.inference_mode()` shapes (0.949 ms vs 1.218 ms = 1.283x @ 32K sl, 1.885 ms vs 2.493 ms = 1.323x @ 65K sl,
#   1.015 ms vs 1.368 ms = 1.348x @ 32K 1-doc sl), tied #1 at N=32K (0.95 ms), and #1 at GQA=8 (0.45 ms vs 0.58 ms = 1.289x);
#   auto-routes GQA=2 to `lag80_gqa4_w4` (`LO_LAGS=32`, 0.47 ms) and GQA=1 to `thalf_w4` (0.51 ms).
# - `sr19_tma_ss_pipe_lag80_gqa4_w4` (Wave-3/5 2-CTA/SM, 95.25 KiB, 0 B spill): 200-step 1.2B ABBA-verified (job 18: -19.71 ms/step),
#   0.94-0.95 ms @ N=32K GQA=4, and #1 at GQA=2 via `LO_LAGS=32` (0.47 ms vs gl2h_tf 0.57 ms = 1.213x).
# - `sr19_tma_ss_pipe_thalf_w4` (Wave-3 2-CTA/SM, 97.25 KiB, 0 B spill): #1 at MHA GQA=1 (0.51 ms vs gl2h_tf 0.58 ms = 1.137x)
#   and universal GQA >= 1 fallback.
CANDIDATES = {
    "sr19_tma_ss_pipe4_ov_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe4_ov_lag80_gqa4_w4",
    "sr19_tma_ss_pipe_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4",
    "sr19_tma_ss_pipe_thalf_w4": "launch_fwd_sr19_tma_ss_pipe_thalf_w4",
}

if hasattr(IAF, "register_a2_candidate"):
    for _cname, _fn_name in CANDIDATES.items():
        IAF.register_a2_candidate("fwd", _cname, _make_fwd_cand(_cname, _fn_name))
