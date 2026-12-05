# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-72` lead, `sr-45`, `sr-08`):
  - **Part A (`sr-72`)**: `op == "dq"` (`sr72_attn_dq64.py`, 200-step PASS at `130M`: `1.0066x` step / `1.05x` op, `sr-72/a1-dq64@c072fed1`, `#81b7c09 #14`) + `sr-72/wip` (`exp_a1f`, combined smoke `Job 21` `ok=True` `1.038x` faster at `130M`, `#81b7c09 #19`, `_band_fwd_a1` `v1` at `0.95 ms` vs `gl2` `1.21 ms` = `1.274x`).
  - **Part B (`sr-45`)**: `op == "dkv"` (`sr45_attn_dkv64.py`, Job 3 200-step ABBA PASS across all 3 shapes in `#81b7c09 #17`; Gen-5 `Job 6` smoke queued in `#81b7c09 #20`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Hypothesis (`a1_fwd64_v4`, branch `sr-08/a1-fwd64-v4`)
1. **Wave-4 Exact `0-ULP` IEEE-754 BF16 `Q * 0.125` Pre-Scaling (`-49.2%` Inner-Loop `FMUL`s, 24/24 SM90 PTX/SASS Audited)**:
   - For `HD == 64`, `sm_scale = 0.125 = 2^-3` is an exact power of 2, and BF16 has the full 8-bit FP32 exponent (`[-126, +127]`), so scaling `Q * 0.125` in SMEM once in the prologue (`_scale_q_smem_slot` + `fence_async_shared()`) preserves every mantissa bit (`0-ULP` bitwise identical WGMMA sums vs `((bias * 8.0) + q @ k^T) * 0.125`) while cutting consumer inner-loop `FMUL`s from `260 -> 132` (`GQA=4`/`2`) and `390 -> 198` (`GQA=3`) (`-49.2%` FMA-pipe contention against `exp2` `LOG2E`, online-softmax `acc * alpha`, and `l_i * alpha`).
2. **Dual-Regime Hopper Portfolio (`12-Warp WS 1 CTA/SM` + `2-CTA/SM NW=4 <= 103 KiB`, `0` Inner-Loop `STL`/`LDL`)**:
   - **`130M`/`520M` (`GQA=4`) & `GQA=2`**:
     - `sr08_ws_gqa4_qs_pv{1,0}` (`_ws_fwd_gqa4_pipe`): `12` warps WS, `NST=5`, `206.36 KiB` SMEM, `0 B` spill, `stl/ldl=0`, `FMUL=132`, `.noinc` verified.
     - `sr08_2cta_hp2_qs_pv1` (`_fwd_2cta_hp2_qscale`): **`2 CTAs/SM`** (`NW=4`, `93.02 KiB <= 113.00 KiB` SMEM, `234` regs, `0 B` spill, `stl/ldl=0`, `FMUL=132`, L2 KV-group swizzle `_swizzle_hp2`, overlapped `qk0 || t1` + `PV0_EARLY`).
   - **`300M` (`GQA=3`)**:
     - `sr08_ws_gqa3p_s192_qs` (`_ws_fwd_gqa3_pair_s192`): `12` warps WS, `192`-row shared lag strip + `NST=4` (`222.34 KiB` SMEM, `stl/ldl=0`, `FMUL=198`, `6x` KV reuse, `.noinc` verified).
     - `sr08_2cta_gqa3_qs` (`_fwd_2cta_gqa3_qscale`): **`2 CTAs/SM`** (`NW=4`, `103.02 KiB <= 113.00 KiB` SMEM, `255` regs, `0 B` spill, `stl/ldl=0`, `FMUL=198`, `3x` KV reuse per CTA = `6x` per SM).
   - **Non-WS Hopper Fallbacks + Zero-LSE `inference_mode`**: `sr08_w8_gqa{4,3}_pipe_qs` (`166.03 KiB`, `227–231` regs, `0 B` spill, `FMUL=132`), `sr08_w4_3cta_e2` (`3 CTAs/SM`, `71.02 KiB`, `0 B` spill), and `WRITE_LSE=False` `need_lse=False` scoring path (`100%` drop-in compatible with `exp_a1f`).
3. **8-GPU Parallel Pre-PG Subprocess Bench (`timeout_s=120`) + Per-PID `/tmp` JIT Cache**:
   - Direct odd-`N` (`293`, `317`) & `1600` FP32/gl2 + `torch.inference_mode()` unit test on every WS and non-WS (`2cta`, `w8`, `w4`) candidate across Ranks `0..7`.

## Packed & `10/10 preflight.py`-Verified Tarballs (`<= 0.12 MiB` each)
1. **Active Queued Smoke Submission — Job `11` (`/workspace/a1_fwd64_v4.tar.gz`, hot-swapped from Job `10` preserving queue age)**:
   - `submission_sha256`: `8cbfada154eff42e48abdeb95b44e9c372638ba8bf47e50260e0fb9b58a362f3` (`120,154 B`, `"smoke": true`, `"test_time_adaptation": false`; `10/10 preflight` PASS including `train`, `score`, `grad_modes`, `lint`, `nanotb_api`; `check_submission: None`; 24-variant SM90 PTX/SASS + `0-ULP` audit PASS).
   - Expected H100 output: `[a1-fwd64-unit] fp32_ref_unit_test ok=True` across all 24 WS/`2-CTA`/`NW=8` variants (odd `N=293/317` + `1600` + `inference_mode`), `[a1-fwd64-opbench]` medians across `130M`/`300M`/`520M` (`need_lse=True` & `False`), 5-step ABBA parity, 65 s clocked loop, `judge ok=True`.
2. **Next Queued Ready — Single-Job All-3-Shape (`130M` + `300M` + `520M`) 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab.tar.gz`)**:
   - `submission_sha256`: `cf60bec6d8ecd1b8581404275f3610d9e4b8a92e607bbaa12fabc5c328667c1d` (`123,362 B`, `"test_time_adaptation": false`; synced with `v4` `sr08_attn_fwd64.py` and `a1_fwd64_bench.py`; `10/10 preflight` PASS + `check_submission: None`). Ready to dispatch the instant Job `11` smoke passes.
