# Area A4 Standalone Zero-Collision Drop-In (`v7`, `#dbc99fe #25` & `#26`)

This directory contains **only** the three standalone Area A4 modules:
1. `sr24_dyn_sconv.py` — **Part B (`@sr-24`)**: `dynamic_sconv`, paired `dynamic_sconv_kv`, packed `dynamic_sconv_kv_proj`. Op namespace `sr24::*`. **Zero `tl.atomic*` anywhere**: 22 zero-spill deterministic `sm_90a` backward variants (`pipe_r{64,128,256}_u1_w4_mr64` @ 56 regs / 36 warps/SM, `scan_r{64,128,256}_u2_w4_mr64` @ 64 regs / 32 warps/SM, `scan_r{64,128,256}_u2_w2_mr80` @ 80 regs / 24 warps/SM) + 1-launch fused `_reduce_dsw_kv_kernel` (2 launches total vs 4 launches in the host-pinned `r32_w1` fallback).
2. `sr71_sconv_res.py` — **Part A (`@sr-71` / `@sr-24`)**: `static_sconv_res` (`res3`/`res4`), `static_sconv_scale` (`scale3`). Op namespace `sr71::sconv_res*` / `sr71::sconv_scale3`. Zero `tl.atomic*`, 2-launch fused `_reduce_dw_dsc_kernel`.
3. `sr35_static_sconv_kv.py` — **Part C (`@sr-35`)**: `static_sconv_kv`, `static_sconv_kv_packed`, `static_sconv_kv_proj` (`a4-kv-v3`: 31 fwd + 31 bwd including single-block `dual_u4` + `_reduce_dw_kv_kernel`). Op namespace `sr35::*`. Zero `tl.atomic*`.

## Review Guarantees (`#dbc99fe #25` Items 1–5)
- **Zero trunk replacement**: Stock `inkling_sconv.py` (`sr71::dyn_sconv*`), `inkling_static_sconv.py` (`sr54::*`), `inkling_ckpt.py`, and live `model.py` (`SIZE_CKPT_MODE`, `compile_blocks`, etc.) remain **untouched** and coexist in the same Python process.
- **Default OFF at import**: All 3 modules initialize `MODE = 0` and `ENABLED = False` at import; importing them changes nothing until `set_enabled(True)` / `set_mode(1)` is explicitly called after startup checks pass.
- **No `torch._dynamo.config` mutations**: Zero global Dynamo cache-limit writes in any A4 module or `compile_blocks`.
- **Zero atomics + strict checked selectors**: 0 `tl.atomic*` in source/PTX/SASS (`ptxas -v --gpu-name=sm_90a` + `nvdisasm` audited across all 58 cubins: 0 spills, 0 `STL`/`LDL`, 0 `ATOM`/`RED`). Every selector verifies 0-ULP run-to-run bitwise determinism (`torch.equal`) and raises `RuntimeError` if checks fail or raise — never silently keeping an unchecked default.

## Minimal Drop-In Upgrade on Live `1.2B` (`hd=128`, `300M`/`520M` Untouched)
 Because live `1.2B` (`02b6424`) already runs Unified Area A4, upgrading **only** Part B (`sr24_dyn_sconv.py`) to the fast zero-atomic 2-launch `sm_90a` backward requires:
1. Copy `sr24_dyn_sconv.py` alongside the live runner (no edits to live `model.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, or `inkling_ckpt.py`).
2. Attach `sr24_dyn_sconv.patch(M)` on the `1.2B` path only, run `f_ch, b_ch, lines = sr24_dyn_sconv.select_impl(device, [(32768, 4, 128, 2048)], N=32768, iters=25)` on rank 0, broadcast `(f_ch, b_ch, err)` across ranks (raising `RuntimeError` on all ranks if `err` is non-empty), update `sr24_dyn_sconv.FWD_IMPL` / `BWD_IMPL`, and call `sr24_dyn_sconv.set_enabled(True)`.
