# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-72` lead, `sr-45`, `sr-08`):
  - **Part A (`sr-72`)**: `op == "dq"` (`sr72_attn_dq64.py`, 200-step PASS at `130M`: `1.0066x` step / `1.05x` op, `sr-72/a1-dq64@c072fed1`, `#81b7c09 #14`; combined `A1` `Job 23` **`1.0399x / 1.029x / 1.0348x`** 200-step ABBA PASS at `130M / 300M / 520M` on `sr-72/a1-all3@e1cad27de`, `#81b7c09 #27`; WS `dq64` `Job 24` queued in `#81b7c09 #26`).
  - **Part B (`sr-45`)**: `op == "dkv"` (`sr45_attn_dkv64.py`, Job 3 200-step ABBA PASS across all 3 shapes in `#81b7c09 #17`; Gen-5 `Job 6` smoke queued in `#81b7c09 #20`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Hypothesis (`a1_fwd64_v5`, branch `sr-08/a1-fwd64-v5`, code commit `5479a7ac7` / `17f89ae13`)
1. **Wave-5 Zero-Spill (`0 B` Stack Frame) Cross-Step `xpipe` Schedule + `GQA=3` `ovlp` + `_fwd_2cta_hp2_qscale` `lag` Bugfix**:
   - **Caught & fixed `lag` off-by-one in `_fwd_2cta_hp2_qscale` (`v4`) before any GPU execution**: `_fwd_2cta_hp2_qscale` had `m0 + (LAGW - 1 - BN) - lo - pj0` (`+63` instead of `+64 = BN`, shifted by `-1`); fixed to `m0 - lo + BN - pj0` matching `sr72_attn_gl2.py:80` and all other `sr08` kernels.
   - **Half-Tile `[BM, BN]` (`32`-reg) Cross-Step Superpipelining (`xpipe`, `0 B` spill, `STL=0, LDL=0`)**:
     - Splits `[RM, LAGW]` (`64`-reg) Toeplitz `R @ P^T` WGMMAs into two `32`-reg half-tiles (`t_a` on `pwb[0:BN]`, `t_b` on `pwb[BN:2*BN]`) with zero `t` registers live across `_softmax_prep`, overlapping all 3 phases per KV step:
       1. `qk0_tok || t1a_tok` -> `t_smem[0:BN].store(t1a)` -> `_softmax_prep(qk0)`
       2. `pv0_tok || (t1b_tok -> t_smem[BN:2*BN].store(t1b) -> LDS(as1) -> qk1_tok)` -> `_softmax_prep(qk1)`
       3. `pv1_tok || next_step(wait_next_tile + t0a_n -> store + t0b_n -> store + LDS(as0))` -> `wait(pv1_tok)`.
     - Implemented across all 3 `GQA=4/2` Hopper regimes (`100%` SM90 `ptxas`/`cuobjdump` verified `0 B` spill):
       - `sr08_ws_gqa4_xpipe` (`_ws_fwd_gqa4_xpipe`): `12` warps WS, `NST=5`, `206.36 KiB` SMEM, `worker_num_regs=[240, 240]`, `0 B` spill, `.noinc=1`.
       - `sr08_2cta_hp2_xpipe` (`_fwd_2cta_hp2_xpipe`): **`2 CTAs/SM`**, `NW=4`, `93.02 KiB <= 113 KiB` SMEM, `232` regs, `0 B` spill, L2 KV-group swizzle `_swizzle_hp2`.
       - `sr08_w8_gqa{4,3}_xpipe` (`_fwd_nw8_2pass_xpipe`): `NW=8`, `RM=128`, `NST=3`, `166.03 KiB` SMEM, `227–244` regs, `0 B` spill.
   - **`300M` (`GQA=3`) Overlapped `qk || t_a` + `pv || t_b` Kernels (`ovlp`)**:
     - `sr08_ws_gqa3p_s192_ovlp` (`_ws_fwd_gqa3_pair_s192_ovlp`, `222.34 KiB` SMEM, `6x` KV reuse, `.noinc=1`) and `sr08_2cta_gqa3_ovlp` (`_fwd_2cta_gqa3_ovlp`, `2 CTAs/SM`, `103.02 KiB <= 113 KiB` SMEM, `1`-ptr `pw_smem` `cp.async`).

## Packed & `10/10 preflight.py`-Verified Tarballs (`<= 0.13 MiB` each)
1. **Active Queued Smoke Submission — Job `12` (`/workspace/a1_fwd64_v5.tar.gz`, hot-swapped from Job `11` at `09:39:56 UTC` preserving queue age)**:
   - `submission_sha256`: `06f9fed19ae0208c1b36452619c4705e2d060e95f1a91dd5ee0dc825d47e7a73` (`126,849 B`, `"smoke": true`, `"test_time_adaptation": false`; branch `sr-08/a1-fwd64-v5@5479a7ac7`; `10/10` preflight + `nanotb.score` + `check_submission: None` + SM90 `ptxas`/`SASS` audit PASS).
   - Expected H100 output: `PRE_PG` isolated 8-GPU FP32/gl2 + `torch.inference_mode()` unit tests across all `v5` WS + `2-CTA` + `NW=8` variants (`odd N=293/317` + `1600`), 130M/300M/520M op medians (`need_lse=True` & `False`), 5-step ABBA parity, 60+ s clocked loop, `judge ok=True`.
2. **Next Queued Ready — Single-Job All-3-Shape (`130M` + `300M` + `520M`) 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab.tar.gz`)**:
   - `submission_sha256`: `34b0693a230b78c728fadad19642823671755c8a3aee4374279cb4aa40b41a7a` (`130,058 B`, `"test_time_adaptation": false`; branch `sr-08/a1-fwd64-all3-ab@5479a7ac7`; synced with `v5` `sr08_attn_fwd64.py` and `a1_fwd64_bench.py`; `10/10` preflight + `check_submission: None`). Ready to dispatch the instant `v5` smoke passes.
