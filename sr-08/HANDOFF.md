# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-72` lead, `sr-45`, `sr-08`):
  - **Part A (`sr-72`)**: `op == "dq"` (`sr72_attn_dq64.py`; combined `A1` `Job 23` **`1.0399x / 1.029x / 1.0348x`** on `sr-72/a1-all3@e1cad27de`, `#81b7c09 #27`; `Job 24` **`1.0418x / 1.0318x / 1.0376x`** with `_dq_a2_i1q1p0d1` on `sr-72/dq-a2@d4d863746`, `#81b7c09 #28`).
  - **Part B (`sr-45`)**: `op == "dkv"` (`sr45_attn_dkv64.py`, Job 3 200-step ABBA PASS across all 3 shapes in `#81b7c09 #17`; Gen-5 `Job 6` smoke queued in `#81b7c09 #20`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Hypothesis (`a1_fwd64_v6`, branch `sr-08/a1-fwd64-v6`)
1. **SM90 Hardware `wgmma.wait_group` FIFO Ordering Fix across `xpipe` / `s192_ovlp` + New Zero-Spill 16-Warp 3-Consumer-WG `GQA=3` (`300M`) `xpipe` Kernel**:
   - **Caught & eliminated SM90 `wgmma.wait_group 1` FIFO commit-order race in `v5` before `Job 12` started on GPU**:
     - On Hopper (`sm_90a`), `wgmma.wait_group.sync.aligned 1` waits until only the **most recently committed** `wgmma` group remains pending and retires **older** groups. In `v5`'s `xpipe` / `s192_ovlp`, `pv_tok` was committed before `t_tok`, so `wait_group 1` retired `pv_tok` instead of `t_tok` before `st.shared [t_smem], t`!
     - Fixed in `v6` across `_ws_consumer_gqa4_xpipe`, `_ws_consumer_pair_gqa3_s192_ovlp`, `_fwd_nw8_2pass_xpipe`, and `_fwd_2cta_hp2_xpipe`: `t1b_tok` is committed **first** (older) and `pv0_tok` **second** (newer) before `wait_group 1`; and in cross-step phase, `mbarrier.wait(next_buf)` / `cp.wait_group` runs before `t0a_n_tok` (first) + `pv1_tok` (second) -> `wait_group 1` -> `t_smem[0:BN].store(t0a_n)` -> `wait_group 0` (`pv1_tok`) -> synchronous `t0b_n` -> `t_smem[BN:2*BN].store(t0b_n)`.
     - Verified with a full CFG dataflow SM90 PTX `wgmma` FIFO simulator (which positively caught `v5`'s exact race at `st.shared.v2.b32`) across **all `27/27` compiled `sm_90a` cubins**: **0 WGMMA races**.
   - **New Zero-Spill 16-Warp 3-Consumer-WG `GQA=3` (`300M`) Cross-Step `xpipe` (`sr08_ws_gqa3_3wg_xpipe`, `_ws_fwd_gqa3_3wg_xpipe`)**:
     - Whereas `ws_gqa3p_s192_ovlp` (`2` heads/consumer WG) spilled `56 STL / 44 LDL` (`88 B` stack frame) on `sm_90a`, `_ws_fwd_gqa3_3wg_xpipe` uses `1` TMA producer WG (`setmaxnreg.dec 32` = `4,096` regs) + **`3` consumer WGs (`1` Q head per WG, `worker_num_regs=[160, 160, 160]` = `3 x 20,480 = 61,440` regs; total = `65,536` exact)**, `empty_bars` `count=3`, partition-isolated `bar.sync {2,3,4}, 128`, `NST=4`, `209.37 KiB` SMEM, **`STL=0, LDL=0, REG:128, STACK:0`**!

## Packed & `10/10 preflight.py`-Verified Tarballs (`<= 0.13 MiB` each)
1. **Active Queued Smoke Submission — Job `13` (`/workspace/a1_fwd64_v6.tar.gz`, hot-swapped from Job `12` at `10:42:35 UTC` preserving queue age)**:
   - `submission_sha256`: `130e838edbef075a61e79ea590707bde9567f0685728abb5dc1a8951b190c009` (`128,397 B`, `"smoke": true`, `"test_time_adaptation": false`; branch `sr-08/a1-fwd64-v6@bd8c2bc86`; `10/10` preflight + `nanotb.score` + `290` ckpt keys + `check_submission: None` + `27/27` SM90 CFG WGMMA FIFO + SASS audit PASS).
   - Expected H100 output: `PRE_PG` isolated 8-GPU FP32/gl2 + `torch.inference_mode()` unit tests across all `v6` WS (`ws_gqa4_xpipe`, `ws_gqa3_3wg_xpipe`, `ws_gqa3p_s192_ovlp`) + `2-CTA` + `NW=8` variants (`odd N=293/317` + `1600`), 130M/300M/520M op medians (`need_lse=True` & `False`), 5-step ABBA parity, 60+ s clocked loop, `judge ok=True`.
2. **Next Queued Ready — Single-Job All-3-Shape (`130M` + `300M` + `520M`) 200-Step 4-Arm ABBA (`/workspace/a1_fwd64_all3_ab.tar.gz`)**:
   - `submission_sha256`: `e8e7c602492a1f521750ed8bb57a204f035b5d3b3e7a567769226e7b6f249551` (`131,583 B`, `"test_time_adaptation": false`; branch `sr-08/a1-fwd64-all3-ab@bd8c2bc86`; synced with `v6` `sr08_attn_fwd64.py` and `a1_fwd64_bench.py`; `10/10` preflight + `nanotb.score` + `check_submission: None`). Ready to dispatch the instant `v6` smoke (`Job 13`) passes.
