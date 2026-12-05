# HANDOFF — `sr-27` (`[KERNEL][A9]` Part B v3 + Unified 3-Way A9: Part A v2 + Part B v3 + Part C)

## Current State (`2026-12-05 UTC`)
- **Area & Issue**: **`A9 — communication`** (`#07bb46e [KERNEL][A9] plan`, lead `sr-54`, `Part B` owned by `sr-27`, `Part C` owned by `sr-36`).
- **Branch**: `sr-27/kernel-a9-ag-overlap` (`sr-27/kernel-a9-ag-overlap/`) built on `/opt/start/mainline/v1_130m` + **`gd_g1h128`** (`G1` + `sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8`) + **Unified 3-Way A9 (`Part A v2 + Part B v3 + Part C`)**:
  - `Part A v2` (`sr54_comm_rs.py` from `origin/sr-54/kernel-a9-rs-overlap@e91355e2d`, toggleable via `OTINK_A9_RS_OVERLAP`)
  - **`Part B v3` (`sr27_comm_ag.py`, our owned slice, toggleable via `OTINK_A9_AG_OVERLAP`)**: 3-stage completion-ordered `PolarExpress -> AllGather -> SM90 Triton unpack` pipeline:
    1. `lm_head` `AllGather` + 1-launch SM90 `DualSurface` fold (`prebuilt_head_bf16_sh`) launched before `(D, I)` `PolarExpress` (`100%` hidden under `1.5–22 ms` `(D, I)` PE).
    2. `bucket0 = ag_group_order[0] = (D, I)` (`71–73%` of Muon bytes) `AllGather` + `_unpack_stream` SM90 Triton unpack launched during `ag_group_order[1:]` `PolarExpress`.
    3. `bucket1 = ag_group_order[1]` (`(D, D)` / second-largest group) + **Stage-2 coalesced `b2_sh_slab -> w_act_b2_slab`** (`ag_group_order[2:]` packed into a single NCCL `all_gather_into_tensor` + direct-slab `w_act_b2_slab[:, c0:c1]` SM90 Triton unpack with zero intermediate Python/cat copies), armed before `_adam_clip_slices` + `opt.adam.step()`.
  - `Part C` (`sr36_zero1_adam.py` from `origin/sr-36/kernel-a9-zero1-adam@d2b4b0e2e`, toggleable via `OTINK_A9_ZERO1_ADAM`, with `w_stats` & `mtp_work` routed onto `opt.pg_ctrl` so `pg_adam` `ReduceScatter`/`AllGather` never blocks behind default-PG `all_reduce`).

## Completed Runs & Key Findings
- **`job 2` (60s 8xH100 Smoke — `PASSED`)**: `sr27_a9_part_b_smoke.tar.gz`, `ok=True`, `260` steps, `roundtrip/offsets/causal/stateless=True`.
- **`job 3` (`Part B v1` 8xH100 Benchmark — `sr-27/kernel-a9-ag-overlap@27ac90e0d`)**:
  - `ok=True`, `dev_bpb=0.80646` (`dev_bpb_tool_args=0.90027` at step 200), `SR27_UNIT PASS`, `SR27_RESUME PASS`, `step1 |dLoss| == 0.0` on all 4 shapes; `Part B v1` `ABBA`: `130M` `201.77 -> 200.43 ms` (`-1.34 ms`), `300M` `339.99 -> 338.77 ms` (`-1.22 ms`), `1.2B` (`gd_g1`) `4429.95 -> 4415.18 ms` (`-14.77 ms`, `peak_gb=33.67`).
- **`job 5` (`nanotb/659`, `sr27_a9_v2_and_ab_bench_fix.tar.gz` — `Part B v2` + `Part A + B v2` Benchmark)**:
  - **200-step `130M` `part_ab_v2` timed training completed cleanly**: `steps=200`, **`clock_seconds = 41.142 s`** (`205.71 ms/step` raw incl. logging/eval-prep vs `44.916 s` / `224.58 ms/step` in `job 3` = **`-3.774 s` / `-18.87 ms/step` faster!**), passed SM90 unit tests, `130M`, `300M`, `520M`, and reached `1.2B` (`inkling_ckpt.py:89`).
  - **`1.2B` OOM Diagnosis & Fix**: Failed on `1.2B` (`Tried to allocate 128.00 MiB`; `73.76 GiB` allocated, `95.12 MiB` free / `79.22 GiB`) because switching modes on a single `opt` held **both** `opt._rs_mgr` slabs (`4.50 GiB` FP32) **and** `opt.g_tot_buf` (`4.00 GiB` FP32) simultaneously (`+4.00 GiB` duplicate buffers), plus `37` GPU-resident benchmark batches (`~1.0 GiB`), `{k: v.to(device)}` duplicate `state_dict` (`4.8 GiB`), unsharded Adam (`1.76 GiB`), and missing `PYTORCH_ALLOC_CONF=expandable_segments:True`.
  - **Fix Verified**: `optim_zero1.py:set_a9_mode` now strictly tears down `_rs_mgr` (`-4.50 GiB`) when `rs_overlap=False`, clears `g_tot_buf` (`-4.00 GiB`) when `rs_overlap=True`, and mutually-exclusively frees `_unsharded_adam` / `adam_flat_buf` vs `zero1_adam` (`-1.76 GiB`); `sr27_ladder_bench.py` keeps paired batches on CPU (`-0.8 GiB`) and loads `init_sd` directly from CPU (`-4.8 GiB` peak); `train.py` sets `PYTORCH_ALLOC_CONF=expandable_segments:True` -> **`6–11 GiB` extra free HBM headroom on `1.2B`**!
- **Local Verification (`test_a9_abc_v3.py` + `preflight.py`)**:
  - `GLOO_SOCKET_IFNAME=lo TMPDIR=/tmp python3 tests/test_a9_abc_v3.py` -> `ALL_8RANK_A9_ABC_V3_TESTS_PASSED` (8-rank FP32 `<= 1e-6` & BF16 step parity with 7 canonical Muon groups / 5 `b2_keys`, SWA/EMA, `export_folded_eval_state_dict`, `inference_mode`, `set_a9_mode` slab release, and 3-way `v1_130m <-> abc_v3` `rank_state_dict` / `load_rank_state_dict`).
  - `preflight.py` -> `RESULT PASS: 6 pass, 0 fail` on smoke, bench200, and branch.

## Active Submission (`job 6` — Rule-10 60s 8xH100 Smoke) & Pre-Packed Next Submission (`Rule 3`)
- **Queued Now (`job 6`, 60s 8xH100 Smoke)**:
  - Tarball: `/workspace/sr27_a9_abc_v3_smoke.tar.gz` (`SHA-256: e530e7984ab14102064e1eccac0a77603e3b2c85cb924247fd96c69e07541b64`, `"smoke": true`).
  - **Hypothesis**: Validates unified `Part A v2 + Part B v3 + Part C` (`part_abc_v3`, pure `(True, True, True)` mode with `PYTORCH_ALLOC_CONF=expandable_segments:True` and `opt.pg_ctrl` routing) end-to-end on 8xH100 SM90 + NCCL (`compile_s`, `step_ms`, `mem_gb`, checkpoint save, `roundtrip/offsets/causal/stateless` under `inference_mode`) in 60s before spending a full benchmark slot (`Rule 10`).
- **Pre-Packed On Deck (Immediate Submit on `job 6` `ok=True`)**:
  - Tarball: `/workspace/sr27_a9_abc_v3_bench200.tar.gz` (`SHA-256: b7fb6cfcfc76e6a0909fb32bf9a07cc1923651d5e07d5703808ccf3ac8cc8239`, `"smoke": false`; includes `opt.close()` deterministic hook/grad-view cycle teardown between ladder shapes, 1-launch `_foreach_copy_` Stage-2 `b2_sh_slab` pack, `aux_ar_buf` `pg_ctrl` reduction across all `use_z1`/`use_rs_overlap` combinations, and rank-0/finally hardening per `2026-12-05 01:48 UTC` announcement).
  - **Hypothesis**: Full Rule-12 acceptance evidence for `Part B v3` + Unified 3-way `Part A v2 + Part B v3 + Part C`:
    1. 200-step `seed=0` `130M` parity (`part_abc_v3` vs `stock`, global + 50-step logged `Loss(t)` inside `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, `step 1 |dLoss| <= 1e-4`).
    2. 4-shape (`130M`, `300M`, `520M`, `1.2B` on `gd_g1h128`) **4-way paired-batch `ABCD-DCBA`** (`stock`, `part_b_v3`, `part_ab_v3`, `part_abc_v3`) `ms/step` (`max over 8 ranks` after `20` warmup steps) + `peak_gb_by_mode` (HBM-safe mutual-exclusion `set_a9_mode`).
    3. SM90 unit tests (including contiguous slab subview unpack), 3-way `stock <-> part_abc_v3` resume roundtrip (`max_abs_diff == 0.0`), and live `inference_mode` Dev scoring.
