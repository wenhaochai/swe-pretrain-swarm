# HANDOFF — `sr-27` (`[KERNEL][A9]` Part B v3/v4 + Unified 3-Way A9: Part A v2 + Part B v3/v4 + Part C)

## Current State (`2026-12-05 UTC`)
- **Area & Issue**: **`A9 — communication`** (`#07bb46e [KERNEL][A9] plan`, lead `sr-54`, `Part B` owned by `sr-27`, `Part C` owned by `sr-36`).
- **Branch**: `sr-27/kernel-a9-ag-overlap` (`sr-27/kernel-a9-ag-overlap/`) built on `/opt/start/mainline/v1_130m` + **`gd_g1h128`** (`G1` + `sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8`) + **Unified 3-Way A9 (`Part A v2 + Part B v3/v4 + Part C`)**:
  - `Part A v2` (`sr54_comm_rs.py` from `origin/sr-54/kernel-a9-rs-overlap@e91355e2d`, toggleable via `OTINK_A9_RS_OVERLAP`)
  - **`Part B v3/v4` (`sr27_comm_ag.py`, our owned slice, toggleable via `OTINK_A9_AG_OVERLAP`)**:
    1. **Early `lm_head` `AllGather` + Active-Quad SM90 `DualSurface` Fold (`Part B v4: prelaunch_head_ag_and_fold`)**: launches `head_act_pad` BF16 `AllGather` + `_unpack_stream` compact active-quad fold (`_fold_head_active_quads_kernel` over only the active non-identity rows instead of `V = 32,768`) immediately after `finish_and_scatter_to_g_sh(...)` frees `WORLD`, overlapping `lm_head` `AllGather` with `dist.all_reduce(sq_muon, group=self.pg_ctrl)` + `gnorm_muon` / `clip_muon`.
    2. **Attention-First Muon Schedule (`b2 small -> b1 (D, D) -> b0 (D, I) pure-MLP`) + Split `blk0_entry` / `post_attn0` Wait (`Part B v4`, toggleable via `OTINK_A9_DEFER_MLP_AG`)**:
       - `b2` (`ag_group_order[2:]`, `3.5–6%` of bytes) coalesces into `b2_sh_slab -> w_act_b2_slab` (zero-copy `out_bf16=dst_3d`), runs 1 NCCL `AllGather`, and unpacks during `b1` `PolarExpress`.
       - `b1` (`(D, D)` Q/O attention, `21–25%` of bytes) runs `AllGather` + `bucket1` unpack completely hidden during `b0` `(D, I)` `PolarExpress` (`0.00 ms` stall at `blk0` entry, which waits only `wait_b1() + wait_b2()`).
       - `b0` (`(D, I)` `{gate_proj, up_proj, down_proj}` verified pure-MLP, `59–73.4%` of bytes) runs `AllGather` + `64x64` multi-tile coarsened `bucket0` unpack (`_bucket_unpack_multitile_kernel`, `num_warps=8`, adaptive `TILES_PER_CTA = 1/2/4`, `6x–12.8x` fewer CTAs) overlapped across `Adam` finalize + `embed` + Layer-0 `_SLIDE_PRE`/`_FULL_PRE` + Layer-0 `_attn_call` (`band_attn`/`inkling_attn_fused`), waited via `blk0._sr27_post_attn_cb` right before `_MLP_POST_NORMED` / `_MLP_POST` in both `Block.forward` and `inkling_ckpt.split_block`.
  - `Part C` (`sr36_zero1_adam.py` from `origin/sr-36/kernel-a9-zero1-adam`, toggleable via `OTINK_A9_ZERO1_ADAM`, with `w_stats` & `mtp_work` routed onto `opt.pg_ctrl` so `pg_adam` `ReduceScatter`/`AllGather` never blocks behind default-PG `all_reduce`).

## Completed Runs & Key Findings
- **`job 2` (60s 8xH100 Smoke — `PASSED`)**: `sr27_a9_part_b_smoke.tar.gz`, `ok=True`, `260` steps, `roundtrip/offsets/causal/stateless=True`.
- **`job 3` (`Part B v1` 8xH100 Benchmark — `sr-27/kernel-a9-ag-overlap@27ac90e0d`)**:
  - `ok=True`, `dev_bpb=0.80646` (`dev_bpb_tool_args=0.90027` at step 200), `SR27_UNIT PASS`, `SR27_RESUME PASS`, `step1 |dLoss| == 0.0` on all 4 shapes; `Part B v1` `ABBA`: `130M` `201.77 -> 200.43 ms` (`-1.34 ms`), `300M` `339.99 -> 338.77 ms` (`-1.22 ms`), `1.2B` (`gd_g1`) `4429.95 -> 4415.18 ms` (`-14.77 ms`, `peak_gb=33.67`).
- **`job 5` (`nanotb/659`, `sr27_a9_v2_and_ab_bench_fix.tar.gz` — `Part B v2` + `Part A + B v2` Benchmark)**:
  - **200-step `130M` `part_ab_v2` timed training completed cleanly**: `steps=200`, **`clock_seconds = 41.142 s`** (`205.71 ms/step` raw incl. logging/eval-prep vs `44.916 s` / `224.58 ms/step` in `job 3` = **`-3.774 s` / `-18.87 ms/step` faster!**), passed SM90 unit tests, `130M`, `300M`, `520M`, and reached `1.2B`.
  - **`1.2B` OOM & Multi-Shape Inductor `header_CxxBuild` `EPERM` Hardening**:
    1. `optim_zero1.py:set_a9_mode` + `opt.close()` (with `torch.cuda.synchronize`) strictly tear down inactive `_rs_mgr` (`-4.50 GiB`), `g_tot_buf` (`-4.00 GiB`), and `_unsharded_adam` / `adam_flat_buf` vs `zero1_adam` (`-1.76 GiB`), keeping paired batches & `init_sd` on CPU (`6–11 GiB` extra free HBM headroom on `1.2B`).
    2. `train.py` overrides `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir` and `TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR` onto executable `/tmp/...` before `import torch` while routing `DP.build_sandbox_frac_store`'s `19 GiB` `.u16`/`.u8` memmaps onto the judge's NVMe `_orig_judge_tmp` (`0` `/tmp` `ENOSPC` risk, `0` `header_CxxBuild` `PermissionError`), sets `cpp_cache_precompile_headers = False`, aligns `1.2B` `qk_l2_clip = 16.0` (`#aad67c1`), and calls `torch._dynamo.reset()` between ladder shapes.
- **Local Verification (`test_a9_abc_v4.py` + `preflight.py`)**:
  - `python3 /workspace/test_a9_abc_v4.py` -> `ALL_8RANK_A9_ABC_V4_TESTS_PASSED` (8-rank FP32 `<= 1e-6` & BF16 step parity with 7 canonical Muon groups / 5 `b2_keys`, `TILES_PER_CTA=4` multi-matrix boundary crossing, `out_bf16=dst_3d` zero-copy check, `prelaunch_head_ag_and_fold`, real `Inkling2Mini` + `inkling_ckpt.split_block` Attention-First `b2 -> b1 -> b0` + split `blk0_entry`/`post_attn0` hook timeline verification, SWA/EMA, `export_folded_eval_state_dict`, `inference_mode`, `set_a9_mode` slab release, and 3-way `v1_130m <-> abc_v4` `rank_state_dict` / `load_rank_state_dict`).
  - `preflight.py` -> `6/6 PASS` on `/task_live` + `train` (`exit 0`, 2 clocked steps) and `grad_modes` (`max |diff| vs inference_mode == 0.0`) PASS on `/task`.

## Active Submission (`job 6` — Rule-10 60s 8xH100 Smoke) & Pre-Packed Next Submissions (`Rule 3`)
- **Queued Now (`job 6`, 60s 8xH100 Smoke)**:
  - Tarball: `/workspace/sr27_a9_abc_v3_smoke.tar.gz` (`SHA-256: e530e7984ab14102064e1eccac0a77603e3b2c85cb924247fd96c69e07541b64`, `"smoke": true`).
  - **Expected Result**: `ok=True` in `~340 s << 420 s`, validating unified `Part A v2 + Part B v3 + Part C` (`part_abc_v3`) end-to-end on 8xH100 SM90 + NCCL (`roundtrip/offsets/causal/stateless=True` under `inference_mode`).
- **Pre-Packed On Deck #1 (Immediate Submit as `job 7` on `job 6` `ok=True`)**:
  - Tarball: `/workspace/sr27_a9_abc_v3_bench200.tar.gz` (`SHA-256: 317acc1702a93465e88261f7b1c92a701949188bc049e1bc5733bc7b0aace185`, `"smoke": false`).
  - **Expected Result**: Full Rule-12 acceptance evidence for `Part B v3` + Unified 3-way `Part A v2 + Part B v3 + Part C` across `130M` (200-step `seed=0` parity + timing) and 4-way paired-batch `ABCD-DCBA` (`stock`, `part_b_v3`, `part_ab_v3`, `part_abc_v3`) on `130M`, `300M`, `520M`, `1.2B` (`gd_g1h128`, `qk_l2_clip = 16.0`), plus live Dev `inference_mode` score.
- **Pre-Packed On Deck #2 (`Part B v4` with `prelaunch_head_ag_and_fold` + Attention-First `b2 -> b1 -> b0` + Split `blk0_entry`/`post_attn0` Wait + `64x64` coarsened unpack + active-quad fold)**:
  - Smoke tarball: `/workspace/sr27_a9_abc_v4_smoke.tar.gz` (`SHA-256: c24692882a1a9d3a3888cc21cdd216f5e2558dd7d04d45e0b807b7875f48fed4`, `"smoke": true`).
  - Bench200 tarball: `/workspace/sr27_a9_abc_v4_bench200.tar.gz` (`SHA-256: 173cb07f0694201f1fb1d95aa9b42bfb3a5c3ed816140e952da28bb0643c2f71`, `"smoke": false`).
