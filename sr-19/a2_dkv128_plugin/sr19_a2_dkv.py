"""sr-19 A2 coordinated `dkv` plug-in: registers zero-spill, zero-atomic SM90a `_dkv` candidates (`sr19_attn_dkv128`)
with `inkling_attn_fused.register_a2_candidate("dkv", ...)`.
`_gl_check` activates them only at `head_dim == 128` when `InklingAttnFused.GL_DKV_A2` is True, verifies each against
`_dkv_v3` on first use (`GL_TOL = (2e-2, 1e-1)`), and locks the fastest per shape.
Import once (`import sr19_a2_dkv  # noqa: F401`) after `inkling_attn_fused`, or place alongside `sr19_a2_fwd.py`."""
from __future__ import annotations

import inkling_attn_fused as IAF
import sr19_attn_dkv128 as _S19_DKV


def _make_dkv_cand(name: str, fn_name: str, all_band_only: bool = False):
    fn = getattr(_S19_DKV, fn_name)
    fb_fn = _S19_DKV.launch_dkv_sr19_ws12_rm64_pk

    def _run(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
        if q.shape[-1] != 128 or r.shape[-1] != 16:
            raise ValueError(f"{name} requires HD == 128 and DR == 16, got HD={q.shape[-1]}, DR={r.shape[-1]}")
        if q.shape[1] % k.shape[1] != 0 or (q.shape[1] // k.shape[1]) not in (1, 2, 4, 8):
            raise ValueError(f"{name} requires GQA in (1, 2, 4, 8), got H={q.shape[1]}, KV={k.shape[1]}")
        if all_band_only and not (is_sliding and window <= rel_ext):
            return fb_fn(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
                         IAF._block_bounds)
        return fn(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, IAF._block_bounds)

    _run.__name__ = _run.__qualname__ = "_dkv_" + name
    return _run


# Locked from 8xH100 smoke job 26 (`d8dd21a6c992f89b7dca6ed919a62ac262d05a672ae5964e539ca0b6c3c9d9e1`, ok=True,
# causal_check=True, roundtrip_check=True, stateless=True, offsets=True, dev_access=[]):
# - `sr19_dkv_ov_pipe2_pk` (2-CTA/SM 4-warp TMA K/V+Q/dO/R/PB + 2-stage dV/dK WGMMA overlap + packed contiguous
#   [LSE, DELTA], 0 B spill, 0 atomics):
#     * 1.2B N=65K mixed (sl=1, w=1024): 3.06 ms vs s70_n4m32 3.71 ms (1.212x, -0.65 ms/call), vs dkv_w8 4.91 ms (1.605x), rms=1.4e-3
#     * 1.2B N=32K 1-doc (sl=1, w=1024): 1.86 ms vs s70_n4m32 2.17 ms (1.167x), rms=9.2e-4
#     * Secondary hd=128 N=16K: GQA=2 (16/8) 0.74 ms vs 0.93 ms (1.257x); GQA=1 (16/16) 0.74 ms vs 0.92 ms (1.243x)
# - `sr19_dkv_ov` (2-CTA/SM 4-warp TMA + async WGMMA/SFU overlap, no prepack launch, 0 B spill, 0 atomics):
#     * 1.2B N=32K mixed (sl=1, w=1024): 1.66 ms vs s70_n4m32 1.95 ms (1.175x, -0.29 ms/call), vs dkv_w8 2.59 ms (1.560x), rms=1.7e-3
# - `sr19_dkv_ov_pipe2` (2-CTA/SM 4-warp TMA + 2-stage dV/dK WGMMA overlap, no prepack, 0 B spill, 0 atomics):
#     * Secondary hd=128 N=16K GQA=8 (16/2): 0.94 ms vs 1.10 ms (1.170x, rms=1.8e-3); 1.68 ms @ 32K, 3.19 ms @ 65K
# - `sr19_dkv_ws12_rm64_pk` (12-warp Ping-Pong WS12 + RM=64 GQA-packed Q/dO/R tile, 0 B spill, 0 atomics):
#     * N=4096 non-SPLIT_FAR full-band (is_sliding=False, w=4096): 0.58 ms vs s70_n4m32 0.88 ms (1.517x, rms=1.2e-3)
# - `sr19_dkv_ws12_pk` (12-warp Ping-Pong WS12 + BM=32 tile, 0 B spill, 0 atomics):
#     * N=4096 non-SPLIT_FAR full-band (is_sliding=False, w=4096): 0.71 ms vs s70_n4m32 0.88 ms (1.239x, rms=1.2e-3)
CANDIDATES = {
    "sr19_dkv_ov_pipe2_pk": ("launch_dkv_sr19_ov_pipe2_pk", True),
    "sr19_dkv_ov": ("launch_dkv_sr19_ov", True),
    "sr19_dkv_ov_pipe2": ("launch_dkv_sr19_ov_pipe2", True),
    "sr19_dkv_ws12_rm64_pk": ("launch_dkv_sr19_ws12_rm64_pk", False),
    "sr19_dkv_ws12_pk": ("launch_dkv_sr19_ws12_pk", False),
}

if hasattr(IAF, "register_a2_candidate"):
    for _cname, (_fn_name, _all_band_only) in CANDIDATES.items():
        IAF.register_a2_candidate("dkv", _cname, _make_dkv_cand(_cname, _fn_name, all_band_only=_all_band_only))
