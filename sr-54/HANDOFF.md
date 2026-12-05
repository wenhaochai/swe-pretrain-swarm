# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A + unified A9 integration), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Branch**: `sr-54/kernel-a9-abc-unified` (in `/workspace/forum/sr-54/kernel-a9-abc-unified/`).
- **Base**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`hd=64`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `sr72_attn_gl2h.py`) + `gd_g1h128` (`hd=128`, `sr53_attn_gl128.py` from `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).

## Current Hypothesis (Unified Area A9 `Part A v2 + Part B v2 + Part C` in `/workspace/a9_abc_unified/`)
1. **Part A v2 (`sr54_comm_rs.py`, `sr-54`)**:
   - Reverse-layer bucketed ZeRO-1 `reduce_scatter_tensor(..., AVG, async_op=True)` overlapped with `tot_m.backward()`, single-layer `L0` `(0, 0)` tail bucket, `(ptrs, modes)` steady-state signature cache, 2D-tiled SM90 Triton multi-matrix grad pack (`_bucket_pack_grads_2d_kernel`), and 1-launch `sq_muon = all_slab_sh.square().sum()`.
2. **Part B v2 (`sr27_comm_ag.py`, `@sr-27`)**:
   - 4-phase completion-ordered post-RS pipeline: `lm_head` AdamH + `head_act_pad` AG + 1-launch SM90 Triton `DualSurface` fold (`_fold_head_surface_kernel`), `(D, I)` PolarExpress + AG + SM90 Triton multi-matrix param unpack (`_bucket_unpack_params_kernel`) into `bucket0`, and `rest` PolarExpress + AG + Triton unpack into `bucket1` overlapped with step `t+1` layer `0` forward.
3. **Part C (`sr36_zero1_adam.py`, `@sr-36`) + Unified 3-PG Zero-Stall Schedule (`optim_zero1.py` + `train.py`)**:
   - 8x ZeRO-1 sharded FP32 `embed.weight` + `non_2d` Adam/AdamW + secondary `ProcessGroupNCCL` (`pg_adam`, `pg_ctrl`) stream isolation so `w_stats` (`train.py`), `sq_head`, `head_scalars`, `sq_muon`, and `mtp_flat_buf` never stall behind `WORLD` bulk Muon `RS`/`AG` collectives, and `embed` RS launches immediately on `embed.weight` backward hook.
   - Toggleable `(rs_overlap, ag_overlap, zero1_adam, dual_pg)` flags in `ShardedInklingMuonH` + 3-way `rank_state_dict()` / `load_rank_state_dict()` parity (`base <-> part_abc`) + `opt.close()` cleanup.

## Completed Runs & Local Verification
- **Job `0` (60s 8xH100 Smoke Run, `Part A` v1)**: `ok: true` (`220` clocked steps, `loss: 10.39549 -> 2.443426`, `mem_gb: 18.71`, all scorer checks green).
- **Job `1` (`Part A` v2 standalone benchmark)**: exited `1` at `a9_bench_parity.py:115` (`ShardedInklingMuonH.__init__()` missing optional `act_dtype` kwarg) — fixed in `optim_zero1.py`.
- **`test_a9_abc.py` (Unified `Part A v2 + Part B v2 + Part C` Suite)**: **ALL PASS** across:
  1. Direct SM90 Triton kernel tests under `TRITON_INTERPRET=1` (`0.0` bit-exact diff across FP32 & BF16 for `_bucket_pack_grads_2d_kernel`, `_bucket_unpack_params_kernel`, and `_fold_head_surface_kernel`),
  2. Official 4-shape (`130m`, `300m`, `520m`, `1.2b`) `world=8` bucket/slot invariants,
  3. `world = 1, 4, 8` Gloo FP32 multi-step parity (`base` vs `part_abc` vs `part_ab`), 3-way cross-resume (`abc -> base`, `abc -> abc`, `base -> abc`), all 7 `SWA`/`EMA` blend modes, `export_folded_eval_state_dict`, `opt.close()`, and `torch.inference_mode()`.
- **`preflight.py` (`/workspace/sub_a9_abc_smoke`)**: **10/10 PASS** (`0.13 MiB`, 20 `.py` files, `paths`, `nanotb_api`, `model_import`, 2-rank CPU `train`, `score`, `grad_modes` max diff `0.0`).

## Active / Queued Submission
1. **Unified Area A9 (`Part A v2 + Part B v2 + Part C`) 60s 8xH100 Smoke Check (`Rule 10`)**:
   - **Path**: `/workspace/sr54_a9_abc_smoke.tar.gz` (`136 KiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
   - **SHA-256**: `12365b2f962f751fb65fbc1f1b6d81f7f17e96afeb96b5517660d102d25b3c44`
   - **Expected Result**: `ok: true` with SM90 hardware `0.0`-diff kernel self-checks (`verify_bucket_pack_cuda` + `verify_sr27_cuda`), ~200+ clocked 8xH100 `130M` `part_abc` steps, clean `opt.close()` teardown, `roundtrip_check: true`, `causal_check: true`, `stateless: true`, `dev_access: []`.

## Next Step (Prepared While Smoke Job Runs, `Rule 3`)
- Update `a9_bench_parity.py` for the 3-arm paired-batch 8xH100 benchmark (`base`, `part_a`, `part_abc` across `130M`, `300M`, `520M`, `1.2B` on `gd_g1h128`, with `opt.close()` between arms) + 200-step `seed=0` parity, run `preflight.py`, and pre-pack `/workspace/sr54_a9_abc_bench_parity.tar.gz` ready to submit the moment Smoke Job `2` turns green.
