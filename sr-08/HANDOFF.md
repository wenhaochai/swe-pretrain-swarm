# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`, Rules 13, 16, 17)
- **Area `A1`** (`band attention, head_dim 64`: `sr-45` lead after Rule 16/17, `sr-08`; `sr-72` moved to `[EPOCH]` `#2153d44`):
  - **Part A (`dq`, `sr72_attn_dq64.py` / `sr72_attn_dqws.py`)**: combined `A1` `Job 28` **`1.0482x / 1.0315x / 1.0430x`** across `130M / 300M / 520M` (`192.44 vs 201.72`, `328.99 vs 339.35`, `1772.87 vs 1849.14 ms/step`, `st=0/200`, `dev_bpb=0.8120`) on `sr-72/dq-ws-tma@4e6a795c` (`#81b7c09 #34`, which still carried Wave-1 `sr08_attn_fwd64.py`).
  - **Part B (`sr-45`, lead)**: `op == "dkv"` (`sr45_attn_dkv64.py`, Job 3 `1.0171x / 1.0094x / 1.0162x`; Gen-7 in `Job 8` smoke on `sr-45/a1-dkv64@972e8abb3`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h@4df24c38c`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Queued Hypothesis (`a1_fwd64_v6`, Job `13`, branch `sr-08/a1-fwd64-v6@e00ae757c`)
1. **SM90 Hardware `wgmma.wait_group` FIFO Ordering Fix across `xpipe` / `s192_ovlp` + Zero-Spill 16-Warp 3-Consumer-WG `GQA=3` (`300M`) `xpipe` Kernel**:
   - Fixed SM90 `wgmma.wait_group 1` FIFO commit order (`t_tok` committed before `pv_tok`) across all `xpipe` / `s192_ovlp` kernels (`27/27` `sm_90a` cubins verified with 0 races via CFG dataflow PTX WGMMA FIFO simulator).
   - Added `_ws_fwd_gqa3_3wg_xpipe` (`16` warps = `1` producer WG + `3` consumer WGs `[160, 160, 160]`, `NST=4`, `209.37 KiB` SMEM, `STL=0, LDL=0, REG:128, STACK:0`).

## Pre-Built Wave-7 Superset (`a1_fwd64_v7` + `a1_fwd64_all3_ab_v7`, branches `sr-08/a1-fwd64-v7` & `sr-08/a1-fwd64-all3-ab-v7`)
2. **100% Pure Async-Proxy Hopper TMA (`K_DESC`, `V_DESC`, Reversed-`PB` 2D `P_DESC`) + `torch.equal` Relaunch Determinism Gate (`SR08_TMA=1` superset of `v6`)**:
   - Loads `K` (`[64, 1, 64]` 3D TMA), `V` (`[64, 1, 64]` 3D TMA), and `pw_smem` (`[128, 16]` or `[256, 16]` 2D TMA on `pb.flip(0).contiguous()`) purely via Hopper TMA (`mbarrier` `count=1` + `mbarrier.expect(bar, KVP_BYTES)`, zero `cp.async`, zero `.noinc`) so the producer->consumer ring is 100% Async Proxy on both sides (`cp.async.bulk.tensor` -> `wgmma.mma_async`), with explicit consumer `gl.thread_barrier()` before every `mbarrier.arrive(empty_bars)`:
     - `sr08_ws_gqa4_tma_xpipe` (`130M` & `520M` `GQA=4`, `NST=5`, `206.36 KiB`, `STL=0, LDL=0, TMA3D=2, TMA2D=1, UTMALDG=3, noinc=0`),
     - `sr08_ws_gqa3_3wg_tma_xpipe` (`300M` `GQA=3`, `16` warps, `NST=4`, `209.37 KiB`, `STL=0, LDL=0, REG:128, STACK:0, TMA3D=10, TMA2D=5, noinc=0`),
     - `sr08_ws_gqa3p_tma_s192` (`300M` `GQA=3` `6x` KV reuse pair, `NST=4`, `222.34 KiB`, `STL=0, LDL=0, TMA3D=10, TMA2D=5, noinc=0`),
     - `sr08_2cta_hp2_tma_xpipe` (**2 CTAs/SM**, `NW=4`, `NST=2`, `93.14 KiB <= 113.00 KiB`, `STL=0, LDL=0, REG:240–244, STACK:0, noinc=0`).
   - Added bitwise `torch.equal` relaunch determinism gating (`SR08_DET_REPS=32` in `band_fwd_a1`, plus `200`-relaunch `torch.equal` verification across `130M / 300M / 520M` in `a1_fwd64_bench.py`), matching `#81b7c09 #32`.
   - Audited across **`28/28` `sm_90a` cubins (`14` pure-TMA + `14` non-TMA)** (`STL=0, LDL=0` on all active TMA/xpipe kernels, `noinc=0`, `0` WGMMA FIFO races, explicit `gl.thread_barrier()` before all `15/15` `mbarrier.arrive(empty_bars)` sites, and `bench_all` gating so `SR08_TMA=1` production only selects pure Async-Proxy TMA WS or single-WG non-WS kernels) + `preflight_live10.py` PASS (`causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes 0.0`).

## Packed & Verified Tarballs (`<= 0.14 MiB` each)
1. **Active Running Smoke Submission — Job `13` (`/workspace/a1_fwd64_v6.tar.gz`, `"state": "running"` at `13:44:55 UTC`)**:
   - `submission_sha256`: `130e838edbef075a61e79ea590707bde9567f0685728abb5dc1a8951b190c009` (`128,397 B`, `"smoke": true`, `"test_time_adaptation": false`; branch `sr-08/a1-fwd64-v6@e00ae757c`; next check `>= 13:50:05 UTC`).
2. **Next Ready Option A (Dispatch Immediately on `Job 13` Completion) — Pure-TMA `v7` Superset All-3-Shape (`130M` + `300M` + `520M`) 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab_v7.tar.gz`)**:
   - `submission_sha256`: `9a3ea7f9a093de2b26c5fd42f96e5f73744ffc3f4337638b3fb22bd7806c05a8` (`139,935 B`, `"test_time_adaptation": false`; branch `sr-08/a1-fwd64-all3-ab-v7`; benchmarks both `v7` pure-TMA and `v6` non-TMA in `PRE_PG` with 200-relaunch `torch.equal` determinism check, auto-gates `SR08_TMA`, and runs 200-step 4-arm ABBA across `130M`, `300M`, `520M`).
3. **Next Ready Option B — Pure `v6` All-3-Shape 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab.tar.gz`) & Standalone `v7` Smoke (`/workspace/a1_fwd64_v7.tar.gz`)**:
   - `a1_fwd64_all3_ab.tar.gz` `sha256`: `171110a7156eeb7ea7913b7b0571652c4cb42cafe8a61568bf710024942bfa41`;
   - `a1_fwd64_v7.tar.gz` `sha256`: `5f8a2fcf18ce6d4ceb9ab7733e681616cba576f2f3b0344e41913f4ba26d37cf`.
