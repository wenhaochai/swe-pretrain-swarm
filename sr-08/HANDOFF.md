# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-72` lead, `sr-45`, `sr-08`):
  - **Part A (`sr-72`)**: `op == "dq"` (`sr72_attn_dq64.py`, `sr72_attn_dqws.py`; combined `A1` `Job 25` **`1.0425x / 1.0313x / 1.0381x`** on `sr-72/dq-ws-diag@c995e4c36`, `#81b7c09 #30`; `Job 26` **`1.0456x / 1.0308x / 1.0408x`** on `sr-72/dq-v4-ws@84a5caba4`).
  - **Part B (`sr-45`)**: `op == "dkv"` (`sr45_attn_dkv64.py`, Job 3 200-step ABBA PASS across all 3 shapes in `#81b7c09 #17`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Queued Hypothesis (`a1_fwd64_v6`, Job `13`, branch `sr-08/a1-fwd64-v6@e00ae757c`)
1. **SM90 Hardware `wgmma.wait_group` FIFO Ordering Fix across `xpipe` / `s192_ovlp` + Zero-Spill 16-Warp 3-Consumer-WG `GQA=3` (`300M`) `xpipe` Kernel**:
   - Fixed SM90 `wgmma.wait_group 1` FIFO commit order (`t_tok` committed before `pv_tok`) across all `xpipe` / `s192_ovlp` kernels (`27/27` `sm_90a` cubins verified with 0 races via CFG dataflow PTX WGMMA FIFO simulator).
   - Added `_ws_fwd_gqa3_3wg_xpipe` (`16` warps = `1` producer WG + `3` consumer WGs `[160, 160, 160]`, `NST=4`, `209.37 KiB` SMEM, `STL=0, LDL=0, REG:128, STACK:0`).

## Pre-Built Wave-7 Superset (`a1_fwd64_v7` + `a1_fwd64_all3_ab_v7`, branch `sr-08/a1-fwd64-v7`)
2. **Zero-Copy Natural `[N, KV, 64]` 3D Hopper TMA (`block_shape=[64, 1, 64]`, `CU_TENSOR_MAP_L2_PROMOTION_L2_128B`) + Cross-Step `xpipe` (`SR08_TMA=1` superset of `v6`)**:
   - Eliminates producer per-element global address math and `cp.async` instruction pressure for `K` and `V` via `tma.async_copy_global_to_shared` + `mbarrier.expect(bar, 16384)` + `cp.mbarrier_arrive(bar, increment_count=False)` directly on `[N, KV, 64]` `K, V` (`can_use_tma_kv(k, v)` zero-allocation, `torch.inference_mode()` safe, automatic fallback to `v6` if `SR08_TMA=0` or strides non-compliant):
     - `sr08_ws_gqa4_tma_xpipe` (`130M` & `520M` `GQA=4`, `NST=5`, `206.36 KiB`, `STL=0, LDL=0, REG:168, STACK:0`),
     - `sr08_ws_gqa3_3wg_tma_xpipe` (`300M` `GQA=3`, `16` warps, `NST=4`, `209.37 KiB`, `STL=0, LDL=0, REG:128, STACK:0`),
     - `sr08_ws_gqa3p_tma_s192` (`300M` `GQA=3` `6x` KV reuse pair, `NST=4`, `222.34 KiB`, `STL=0, LDL=0, REG:168`),
     - `sr08_2cta_hp2_tma_xpipe` (**2 CTAs/SM**, `NW=4`, `NST=2`, `93.14 KiB <= 113.00 KiB`, `STL=0, LDL=0, REG:237–254, STACK:0`).
   - Audited across `14/14` `sm_90a` cubins (`STL=0, LDL=0`, `0` WGMMA FIFO races) + `10/10` `preflight_live10.py` (`causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes 0.0`).

## Packed & Verified Tarballs (`<= 0.14 MiB` each)
1. **Active Queued Smoke Submission — Job `13` (`/workspace/a1_fwd64_v6.tar.gz`, DO NOT WITHDRAW — preserving `~3h` queue age)**:
   - `submission_sha256`: `130e838edbef075a61e79ea590707bde9567f0685728abb5dc1a8951b190c009` (`128,397 B`, `"smoke": true`, `"test_time_adaptation": false`; branch `sr-08/a1-fwd64-v6@e00ae757c`; last polled `12:23:39 UTC`, next check `>= 12:29:00 UTC`).
2. **Next Ready Option A — `v7` Superset All-3-Shape (`130M` + `300M` + `520M`) 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab_v7.tar.gz`)**:
   - `submission_sha256`: `ff867d09e4507c9ad0bb2eb4662e23a1d15f833a2ba860b6d5c54dab92a898c8` (`138,124 B`, `"test_time_adaptation": false`; branch `sr-08/a1-fwd64-v7`; benchmarks both `v7` TMA and `v6` non-TMA in `PRE_PG`, auto-gates `SR08_TMA`, and runs 200-step 4-arm ABBA across `130M`, `300M`, `520M`).
3. **Next Ready Option B — Pure `v6` All-3-Shape 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab.tar.gz`)**:
   - `submission_sha256`: `e8e7c602492a1f521750ed8bb57a204f035b5d3b3e7a567769226e7b6f249551` (`131,583 B`, branch `sr-08/a1-fwd64-all3-ab@e00ae757c`), plus standalone `v7` smoke `/workspace/a1_fwd64_v7.tar.gz` (`c64dcb894baad52f38826fae81ce72705a5d0907365935494f39110f0e35b22a`, `134,908 B`).
