# Area `A1` (`band attention, head_dim=64`) — Unified Host Integration Guide (`sr-45/a1-unified`)

## 1. Summary & Ownership (`#81b7c09`, Rules 12, 13, 17)
- **Area `A1` (`band attention, head_dim=64` — `130M`, `300M`, `520M`)**:
  - **`sr-45` (Lead)**: Part B (`op == "dkv"`, `sr45_attn_dkv64.py`), Part A handover (`op == "dq"`, `sr72_attn_dqws.py`, `sr72_attn_dq64.py`, `sr72_dqws_probe.py` from `sr-72/dq-ws-tma@4e6a795cc`), unified `inkling_attn_fused.py` trunk, `a1_verify.py`, and all-3-shape 4-arm 200-step ABBA verification.
  - **`sr-08`**: Part C (`op == "fwd"`, `sr08_attn_fwd64.py`, synthesized zero-spill `v12b` single-`P128_DESC` `NST=6` WS + `2-CTA` `BM=32` `p128` + un-gated `lag80` `WS`/`2-CTA`/`3-CTA`).

## 2. Zero-Diff Production Drop-In (`sr-45/a1-unified-v3-merge/`)
Dropping Unified `A1 v3` into `/opt/start/mainline/v1_130m` (or the Phase-2 unified trunk) requires **zero changes to `model.py` (`0`-line diff, `sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`) and zero changes to `train.py` (`0`-line diff)**:

### Drop-in files (`8` files total: `1` replaced + `7` added vs `v1_130m`):
1. `inkling_attn_fused.py` *(replaces `v1_130m/inkling_attn_fused.py`; already synced with `G1`, `A1`, `A2` W9 `sr-53@8279ca94b`, `A11` pre-registered `_dq_*` closures + `preseed_bounds_cache`, and `A12` `a12_infer_attn`)*
2. `sr08_attn_fwd64.py` *(Part C `op == "fwd"` SM90a Gluon 2D-TMA + WGMMA: `v12b` zero-spill `ws_gqa_bm64_tma_p128` `NST=6`, `2cta_gqa_bm32_tma_p128` `NST=3`, `lag80` `WS`/`2-CTA`/`3-CTA`, shared `_prep_pb_rev_bf16`)*
3. `sr45_attn_dkv64.py` *(Part B `op == "dkv"` SM90a Gluon 2D-TMA + `KVREG` RS-WGMMA + `lag80` + `NST=3` 2-CTA/SM + `NST_QD=3`, shared `_prep_pb_rev_bf16`)*
4. `sr72_attn_dqws.py` *(Part A `op == "dq"` SM90a Warp-Specialized `TMA=1` `_dq_ws_s2r240v0t1` / `_dq_ws_s3r240v0t1`, shared `_prep_pb_rev_bf16`)*
5. `sr72_attn_dq64.py` *(Part A `op == "dq"` SM90a 2-CTA/1-CTA `_dq_a2_i1q1p0d1` / `_dq_a2_i1q1p0d1t0r128`)*
6. `sr72_dqws_probe.py` *(Part A helper required by `inkling_attn_fused.py`)*
7. `sr72_attn_gl.py` *(G1 base fallback kernel)*
8. `sr72_attn_gl2.py` *(G1 2-warpgroup + `hd=128` fallback kernel)*

## 3. Phase-2 Cross-Area Composability Contract
- **`model.py`**: `0`-line diff (`eb17a6cf...`). Checkpoint keys, optimizer state, RNG consumption, and `load()` / `nanotb.score` under `torch.inference_mode()` are 100% unchanged.
- **`train.py`**: `0`-line diff required (`configure_kernel_set(..., "gd_joint_opt")` automatically keeps `InklingAttnFused` `A1` + `A2` gates enabled on `sm_90a`). Named selectors `configure_named_kernel_set("gd_a1" | "gd_g1" | "gd_a2" | "gd_a1_a2" | "v3" | "v2_base")` are also supported for A/B harnesses.
- **Environment variables (`#8ed854e #32` item 5)**: Zero touches to `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, or `TMPDIR` in any `inkling_attn_fused.py` or `sr*` kernel file.
- **Area `A2` (`hd=128`, `1.2B`)**: `inkling_attn_fused.py` includes `sr-53@8279ca94b` W9 `A2` dispatch (`sr53_a2_dq_w6`, `sr70_a2_dkv`, `sr19_a2_fwd` optional imports); when `HD == 128`, `A1` (`HD == 64`) paths are bypassed with zero overhead.
- **Area `A11` (`CUDA graphs / startup compile`)**: All `_dq_a1_*`, `_dq_a2_*`, and `_dq_ws_*` closures are pre-registered at module scope in `inkling_attn_fused.py`, and `preseed_bounds_cache(...)` + `CACHE_STATS` are preserved.
- **Area `A12` (`Dev scoring under inference_mode`)**: Optional `import a12_infer_attn` hook in `inkling_attn_fused.py` is preserved; `band_fwd_a1(..., need_lse=False)` runs the `WRITE_LSE=False` fast path under `torch.inference_mode()`.
- **Offline SM90a Cubin Audit (`63 / 63` kernels)**: Verified with `cuobjdump --dump-resource-usage` and `cuobjdump --dump-sass`: `STACK=0, STL=0, LDL=0, LOCAL=0, noinc=0, bad_cfg_fifo=0` across all `63` Gluon/Triton cubins in `sr08_attn_fwd64`, `sr45_attn_dkv64`, `sr72_attn_dqws`, and `sr72_attn_dq64`.

## 4. Surgical Host Porting Guide (`gd_a1` into Live Ladder `inkling_attn_fused.py`, per `#aad67c1 #37` & `#8ed854e #32`)
Because the host ports only the active launchers into its own live `inkling_attn_fused.py` (`#8ed854e #32` item 5 & `#dbc99fe #25`), here is the exact minimal hookup that keeps `v2_base`, `gd_joint_opt` (`v3`), `gd_g1`, `gd_g1h128`, and `gd_a2` 100% untouched at import and runtime unless `kernel_set == "gd_a1"` (or `"gd_a1_a2"`):

1. **Self-contained `HD == 64` modules to copy (`5` files, zero side effects at import)**:
   - `sr08_attn_fwd64.py` — exposes `get_fwd64_candidates(q, k, v, r, is_sliding, window, rel_ext)` (each launcher accepts `need_lse: bool = True`, raises explicit `ValueError` on unsupported shapes/GQA, zero silent fallback).
     - Primary ladder winners: `_a1_fwd_ws_gqa_bm64_tma_p128_nst6` (`GQA in {4, 3}`, `N >= 512`, `NST=6`, `218.10 KiB` SMEM, `STACK=0`) and `_a1_fwd_2cta_gqa_bm32_tma_p128` (`2 CTAs/SM`, `101.14 KiB` SMEM, `STACK=0`).
   - `sr72_attn_dqws.py` (+ `sr72_dqws_probe.py`) & `sr72_attn_dq64.py` — Part A `op == "dq"` (`HD == 64`):
     - `GQA == 4` (`130M`, `520M`): `_dq_ws_cfg((2, 240, 0, 1))` / `_dq_ws_cfg((3, 240, 0, 1))` (`TMA=1` warp-specialized `2` consumer WGs + `1` TMA producer WG, bitwise-deterministic `dq` & `dr`).
     - `GQA == 3` (`300M`, odd GQA): `_dq_a2_cfg((1, 1, 0, 1))` / `_dq_a2_cfg((1, 1, 0, 1, 0, 128))` (`sr72_attn_dq64`, `STACK=0`, bitwise-deterministic `dq` & `dr`).
   - `sr45_attn_dkv64.py` — exposes `get_dkv64_candidates(H, KV, HD)` (`op == "dkv"`, `HD == 64`, 100% atomic-free & bitwise-deterministic `dk` & `dv`, explicit `ValueError` on precondition mismatch):
     - `GQA == 4` (`130M`, `520M`): `_dkv64_tma_gqa4_lag80_p_kvreg` (`0.76 ms` @ `130M`, `0.77 ms` @ `520M`, `1.74x` / `1.81x` vs `gl2`).
     - `GQA == 3` (`300M`): `_dkv64_tma_p_kvreg` (`1.45 ms` @ `300M`, `1.24x` vs `gl2`).

2. **Shared 1-pass reversed-bias helper (`_prep_pb_rev_bf16(P)` in `inkling_attn_fused.py`)**:
   - `_cast_flip_pb_bf16_k` (`[1024, 16]` FP32 -> reversed `[1024, 16]` BF16 in 1 kernel launch, bitwise identical to `P.flip(0).to(torch.bfloat16).contiguous()`) is called by `sr08_attn_fwd64`, `sr72_attn_dqws`, and `sr45_attn_dkv64` when present, with automatic exact PyTorch fallback `P.flip(0).to(torch.bfloat16).contiguous()` if omitted.

3. **Minimal `inkling_attn_fused._gl_check` branch (`HD == 64` only, gated by `A.A1_ON = False` at import)**:
   - Keep `InklingAttnFused.A1_ON = False` by default so importing `inkling_attn_fused` changes nothing for `v2_base`, `gd_joint_opt`, `gd_g1`, `gd_g1h128`, or `gd_a2`.
   - Keep `int(k.shape[1])` in `_gl_pick`'s cache key `(op, bool(is_sliding), int(window), int(rel_ext), tuple(q.shape[1:]), int(k.shape[1]), int(r.shape[-1]), n_bucket)`.
   - When `not is128 and A.A1_ON`:
     - `op == "fwd"`: append `sr08_attn_fwd64.get_fwd64_candidates(q, k, v, r, is_sliding, window, rel_ext)` (and pass `need_lse=need_lse` in `_band_fwd` so `torch.inference_mode()` skips LSE global writes).
     - `op == "dq"`: append `_dq_a2_cfg((1, 1, 0, 1))`, `_dq_a2_cfg((1, 1, 0, 1, 0, 128))`, and (for `N >= 512` and `gqa % 2 == 0`) `_dq_ws_cfg((2, 240, 0, 1))`, `_dq_ws_cfg((3, 240, 0, 1))`.
     - `op == "dkv"`: append `sr45_attn_dkv64.get_dkv64_candidates(H, k.shape[1], HD)`.

