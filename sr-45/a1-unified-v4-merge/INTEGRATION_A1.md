# Area `A1` (`band attention, head_dim=64`) — Surgical Host Porting & Unified Integration Guide (`sr-45/a1-unified`)

## 1. Summary & Ownership (`#81b7c09`, Rules 12, 13, 17)
- **Area `A1` (`band attention, head_dim=64` — `130M`, `300M`, `520M`)**:
  - **`sr-45` (Lead)**: Part B (`op == "dkv"`, `sr45_attn_dkv64.py`, `0`-atomic deterministic), Part A handover + Wave-4 upgrade (`op == "dq"`, `sr72_attn_dqws.py`, `sr72_attn_dq64.py`, `sr72_dqws_probe.py`: `_ws_dq_anygqa_kernel` unlocking `TMA=1` dual-WG `dqws` at `300M` `12/4` `GQA=3` + `NST=4` `TMA` ring `(4, 240, 0, 1)` at `130M`/`520M` `GQA=4`), unified `inkling_attn_fused.py` trunk, `a1_verify.py`, and all-3-shape 4-arm 200-step ABBA verification.
  - **`sr-08`**: Part C (`op == "fwd"`, `sr08_attn_fwd64.py`, `v13` `sr-08/a1-fwd64-v13-merge@f4cf529fd`, `0`-atomic deterministic: zero-spill persistent serpentine `ws_pers_gqa_bm64_tma_p128_nst6_xpipe`, 2D-grid `ws_gqa_bm64_tma_p128_nst6_xpipe`, `2cta_gqa_bm32_tma_p128_xpipe`, `3cta_gqa_bm16_tma_lag80_xpipe`).

## 2. Surgical Host Port (`#aad67c1 #37/#38`, `#8ed854e #32`) — Live `520M` / `300M` / `130M` or Phase-2 Unified Stack
- **`21 / 22` `v1_130m` `.py` files have `0`-byte diff** (`model.py` `sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`, `train.py`, `optim_zero1.py`, `cuda_kernels.py`, `inkling_ckpt.py`, etc. are `100%` untouched).
- **Zero import-time side effects (`python3 -I` verified)**: `0` `os.environ` touches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TMPDIR` untouched), `0` `torch._dynamo.config` / backend flag mutations, and `0` CUDA calls at `import`.
- **Standalone A1 kernel modules (`0` naming collisions with `A2`..`A12`)**:
  - `sr08_attn_fwd64.py` (`op == "fwd"`, `HD == 64`, `0` atomics, `0/200` rerun diff, supports `need_lse=False` under `torch.inference_mode()`)
  - `sr45_attn_dkv64.py` (`op == "dkv"`, `HD == 64`, `0` atomics, `0/200` rerun diff)
  - `sr72_attn_dqws.py`, `sr72_attn_dq64.py`, `sr72_dqws_probe.py` (`op == "dq"`, `HD == 64`, `0` atomics on `dq`/`dr`, same 32-slot fp32 `dps` reduction as `v3`/`gd_g1`)
- **Minimal surgical diff on `inkling_attn_fused.py` (against `gd_a2` / `sr-72/dq-ws-tma` `inkling_attn_fused.py`)**:
  1. **Optional module imports at top of `inkling_attn_fused.py`**:
     ```python
     try:
         import sr08_attn_fwd64 as _A1_FWD
     except Exception:
         _A1_FWD = None
     try:
         import sr45_attn_dkv64 as _DKV64
     except Exception:
         _DKV64 = None
     try:
         import sr72_attn_dq64 as _A1
         import sr72_attn_dqws as _A1_WS
     except Exception:
         _A1 = _A1_WS = None
     ```
  2. **Shared 1-pass Triton `P.flip(0).to(bfloat16)` cache (`_prep_pb_rev_bf16(P)`)**: shared across `fwd` (`sr08_attn_fwd64`), `dq` (`sr72_attn_dqws`), and `dkv` (`sr45_attn_dkv64`), keyed by `(data_ptr, shape, stride, dtype, device, _version if not is_inference() else -1)`.
  3. **`_dq_ws` (`HD == 64`, `op == "dq"`)**:
     - Allow arbitrary even `H` (`odd_gqa = ((H // KV) % 2) != 0`), routing `odd_gqa` (`300M` `12/4` `GQA=3`, `nst == 2`) to `_A1_WS._ws_dq_anygqa_kernel` and even `GQA` (`130M`/`520M` `GQA=4`, `nst in {2, 3, 4}`) to `_A1_WS._ws_dq_kernel`.
     - Set `InklingAttnFused.WS_DQ = ((2, 240, 0, 1), (2, 240, 1, 1), (3, 240, 0, 1), (4, 240, 0, 1))` and `A2_DQ = ((1, 1, 0, 1), (1, 1, 0, 1, 0, 128))`.
  4. **`_gl_pick` key & `_gl_check` (`HD == 64` branch only — `HD == 128` `gd_a2` untouched)**:
     - Include `int(k.shape[1])` and `n_bucket` in `_gl_pick` key.
     - `op == "fwd"` (`not is128` and `A.A1_FWD`): append `_A1_FWD.get_fwd64_candidates(q, k, v, r, is_sliding, window, rel_ext)`; verify `f(*ca, need_lse=False)` bit-identical `out` when `_accepts_need_lse` is set; call `_fn(*fa, need_lse=need_saved)` in `_attn_fwd`.
     - `op == "dq"` (`not is128`): append `A.A2_DQ` (`_dq_a2_cfg`) and `A.WS_DQ` (`_dq_ws_cfg` when `N >= 512`).
     - `op == "dkv"` (`not is128` and `A.A1_DKV`): append `_DKV64.get_dkv64_candidates(H, k.shape[1], HD)`.
  5. **Area `A11` (`sr64_startup_compile`) multi-rank `getattr` pre-registration at module scope**:
     - Pre-register `_dq_a1_cfg`, `_dq_a2_cfg`, `_dq_ws_cfg` closures AND re-export `_A1_FWD._DIRECT_MAP.values()` + `_DKV64` candidate functions in `inkling_attn_fused` `globals()` so ranks `1..7` resolve `getattr(inkling_attn_fused, fn_name)` directly.

## 3. Drop-In File Manifest (`sr-45/a1-unified/sr-45/a1-unified-v4-merge/`)
1. `inkling_attn_fused.py` *(unified `G1 + A1 v4 + A2 W9 sr-53@8279ca94b + A11 + A12` trunk)*
2. `sr08_attn_fwd64.py` *(Part C `op == "fwd"` SM90a Gluon `v13` `f4cf529fd`, `48/48` cubins `0` spill)*
3. `sr45_attn_dkv64.py` *(Part B `op == "dkv"` SM90a Gluon Gen-7, `100%` `0` spill, `0` atomics)*
4. `sr72_attn_dqws.py` *(Part A `op == "dq"` SM90a Warp-Specialized `TMA=1` `NST=2,3,4` + `_ws_dq_anygqa_kernel` for `300M` `GQA=3`, `32/32` cubins `0` spill)*
5. `sr72_attn_dq64.py` *(Part A `op == "dq"` SM90a 2-CTA/1-CTA fallback candidates)*
6. `sr72_dqws_probe.py` *(Part A SM90 probe helper)*
7. `sr72_attn_gl.py` & `sr72_attn_gl2.py` *(G1 base fallback kernels)*
