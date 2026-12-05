"""sr-19 A2 Part C plug-in: registers zero-spill SM90a `_band_fwd` candidates (`sr19_attn_fwd128`) with sr-53's
shared A2 harness through `inkling_attn_fused.register_a2_candidate("fwd", ...)`.
`_gl_check` activates them only at `head_dim == 128` when `InklingAttnFused.GL_FWD_A2` is True, verifies each against
`_band_fwd_v3` on first use (`GL_TOL = (2e-2, 1e-1)`), and locks the fastest per shape (including `need_lse=False`
under `torch.inference_mode()`).
Import once (`import sr19_a2_fwd  # noqa: F401`) after `inkling_attn_fused`."""
from __future__ import annotations

import inspect

import inkling_attn_fused as IAF
import sr19_attn_fwd128 as _S19


def _make_fwd_cand(name: str, fn_name: str):
    fn = getattr(_S19, fn_name)
    accepts_need_lse = "need_lse" in inspect.signature(fn).parameters

    def _run(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
        if q.shape[-1] != 128 or r.shape[-1] != 16:
            raise ValueError(f"{name} requires HD == 128 and DR == 16, got HD={q.shape[-1]}, DR={r.shape[-1]}")
        if q.shape[1] % k.shape[1] != 0:
            raise ValueError(f"{name} requires H % KV == 0, got GQA ratio H={q.shape[1]}, KV={k.shape[1]}")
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
    "sr19_tma_ss_qshfl_gqa_w4": "launch_fwd_sr19_tma_ss_qshfl_gqa_w4",
    "sr19_tma_ss_qshfl_msplit_gqa_w4": "launch_fwd_sr19_tma_ss_qshfl_msplit_gqa_w4",
    "sr19_tma_ss_qshfl_pcont_gqa_w4": "launch_fwd_sr19_tma_ss_qshfl_pcont_gqa_w4",
    "sr19_qshfl_2pass_gqa4_w4": "launch_fwd_sr19_qshfl_2pass_gqa4_w4",
    "sr19_qshfl_2pass_ov_gqa4_w4": "launch_fwd_sr19_qshfl_2pass_ov_gqa4_w4",
}

# Locked from 8xH100 smoke job 26 (`d8dd21a6c992f89b7dca6ed919a62ac262d05a672ae5964e539ca0b6c3c9d9e1`, ok=True,
# causal_check=True, roundtrip_check=True, stateless=True, offsets=True, dev_access=[]):
# - `sr19_qshfl_2pass_ov_gqa4_w4` (Wave-8 2-CTA/SM, 109.03 KiB, 0 B spill, 2-pass intra-CTA M-tile sharing BM=16x2=32
#   cutting K+V L2->SMEM TMA traffic -50% + quad-shuffle SMEM-free lag bias + async QK/bias overlap):
#     * 1.2B N=65K mixed (sl=1, w=1024): 1.64 ms vs gd_a2 lag80 1.81 ms (1.104x), vs gl2h_tf 2.28 ms (1.390x), vs v3 8.60 ms (5.24x), rms=1.6e-3
#     * 1.2B N=32K mixed (sl=1, w=1024): 0.88 ms vs gd_a2 lag80 0.96 ms (1.091x), vs gl2h_tf 1.17 ms (1.330x), vs v3 4.48 ms (5.09x), rms=1.9e-3
#     * 1.2B N=32K 1-doc (sl=1, w=1024): 0.97 ms vs gd_a2 lag80 1.04 ms (1.072x), vs gl2h_tf 1.30 ms (1.340x), rms=1.9e-3
# - `sr19_qshfl_2pass_gqa4_w4` (MODE=0 twin of 2-pass quad-shuffle, 2-CTA/SM, 109.03 KiB, 0 B spill):
#     * 1.2B `torch.inference_mode()` (`need_lse=False`): 0.874 ms vs 1.218 ms (1.394x @ 32K), 1.727 ms vs 2.456 ms
#       (1.422x @ 65K), 0.936 ms vs 1.321 ms (1.411x @ 32K 1-doc), inf_rms=1.4e-5; tied #1 at N=32K train (0.88 ms)
# - `sr19_tma_ss_qshfl_msplit_gqa_w4` (Wave-7 2-CTA/SM quad-shuffle + interior/boundary mask split, GQA in {2, 4, 8}):
#     * Secondary hd=128 N=16K GQA=8 (16/2): 0.38 ms vs lag80 0.46 ms (1.211x), vs gl2h_tf 0.58 ms (1.526x), rms=1.8e-3
# - `sr19_tma_ss_qshfl_gqa_w4` (Wave-7 2-CTA/SM quad-shuffle, GQA in {2, 4, 8}): 0.90 ms @ 32K, 1.72 ms @ 65K
# - `sr19_tma_ss_pipe4_ov_lag80_gqa4_w4` (Wave-5 2-CTA/SM): #1 at inference_mode N32K_mixed_full (3.802 ms vs 4.163 ms)
# - `sr19_tma_ss_pipe_lag80_gqa4_w4` & `sr19_tma_ss_pipe_thalf_w4`: #1 at GQA=2 (0.48 ms) & GQA=1 (0.51 ms), and
#   retained so `set_a2_attn_mode("gd_a2")` (`A2_FORCE_FWD`) stays 100% unchanged for ABBA controls.
CANDIDATES = {
    "sr19_qshfl_2pass_ov_gqa4_w4": "launch_fwd_sr19_qshfl_2pass_ov_gqa4_w4",
    "sr19_qshfl_2pass_gqa4_w4": "launch_fwd_sr19_qshfl_2pass_gqa4_w4",
    "sr19_tma_ss_qshfl_msplit_gqa_w4": "launch_fwd_sr19_tma_ss_qshfl_msplit_gqa_w4",
    "sr19_tma_ss_qshfl_gqa_w4": "launch_fwd_sr19_tma_ss_qshfl_gqa_w4",
    "sr19_tma_ss_pipe4_ov_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe4_ov_lag80_gqa4_w4",
    "sr19_tma_ss_pipe_lag80_gqa4_w4": "launch_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4",
    "sr19_tma_ss_pipe_thalf_w4": "launch_fwd_sr19_tma_ss_pipe_thalf_w4",
}

if hasattr(IAF, "register_a2_candidate"):
    for _cname, _fn_name in CANDIDATES.items():
        IAF.register_a2_candidate("fwd", _cname, _make_fwd_cand(_cname, _fn_name))

# Auto-register co-located `sr19_a2_dkv` when placed in the same directory (e.g. `sr-53/a2-joint`), while remaining
# optional when only `fwd` files are copied.
try:
    import sr19_a2_dkv as _SR19_A2_DKV  # noqa: F401
except ModuleNotFoundError as _e:
    if _e.name != "sr19_a2_dkv":
        raise
    _SR19_A2_DKV = None
