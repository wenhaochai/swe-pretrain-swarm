- **Completed on 8xH100 — Kernel Campaign (`Area A11`, `Part B`, `#e7825e3`) Smoke v3 (`Job 4`) — `PASS` (`ok=True`)**:
  - **Tarball**: `/workspace/sr63_a11_cudagraphs_smoke_v3.tar.gz` (`sha256=d54fec2cee851c0d11f5db2c0519035f3c6ad5d2382641696af41cb8adc3ac54`, `sr-63/a11_part_b_smoke/`).
  - **Live 8xH100 Result**:
    - `ok=True`, `causal_check=true`, `roundtrip_check=true`, `error=null`, `killed=false`, `total_seconds=237.9 s`, `score_seconds=20.07 s` (`torch.inference_mode()` safe).
    - `[sr63_verify] PASS SM90 CUDAGraph fwd+bwd+ckpt+inference_mode (29.19s)` (`6l_hd64`, `6l_hd128_ckpt`, `6l_hd64_aot_donated`: `max_h_diff = 0.0`, `infer_diff = 0.0`, `max_rel_g_diff <= 1.44e-7`).
    - `130M` (`gd_joint_opt` + `sr63_cuda_graphs`) capture & training: `cg_capture_s = 2.32 s` (`cg_segments = 3`), `step_seconds_median = 0.20014 s` (`step 2: 199.54 ms`, `step 50: 199.69 ms`), training `mem_gb = 6.23 GiB`.

- **Completed on 8xH100 — Standalone `Part B` `bench200` v1 (`Job 5`, `nanotb/781`) — Diagnostic OOM at `2,260.63 s` Fixed**:
  - **Tarball**: `/workspace/sr63_a11_cudagraphs_bench200.tar.gz` (`sha256=162e5bf16d99678bf6ad9d28d2df285f550a9082088d5ab60459356245e3debf`).
  - **Result & Root Cause**: Completed `130m`, `300m`, and all 4 `520m` ABBA 200-step arms (`stock_1, cand_1, cand_2, stock_2`) cleanly in `37.7 min`, then hit CUDA OOM by `128 MiB` (`79.20 / 79.22 GiB`) on the 4th `520M` (`B=32, act_ckpt=0`) `install_graphed_trunk` inside `_verify_live_resume_switch()` (`sr63_a11_bench.py:661`).
  - **Fixes in `v2`**:
    1. **Zero-copy inter-segment static I/O (`q_in`, `h`, `*all_nbs`) + Step-2 warmup cleanup + `empty_cache()` (`sr63_cuda_graphs.py`)**: Shares `seg[0..j].static_outputs` zero-copy with `seg[j+1].static_inputs[1:]` (`data_ptr()` equality skips `_foreach_copy_`), deletes dead Step-2 probe locals (`-3.16 GiB`) + flushes default-pool cache (`-1.22 GiB`) before private-pool `self.mempool` capture, and frees `muon_grad_flat_buf` (`-2.0 GiB` at `520M`, `-4.2 GiB` at `1.2B`) on `uninstall_graphed_trunk()`. Saves **`-10.6 GiB` peak HBM & `-12.5 GiB/step` HBM memcpy at `520M`** (`~66 GiB / 79.2 GiB`, `>13 GiB` headroom) and **`-12.3 GiB` HBM & `-15.0 GiB/step` memcpy at `1.2B`**.
    2. **Zero-GPU-bytes disk resume check + immediate `SR63_A11_BENCH_ARMS` & `SR63_A11_SUMMARY` logging (`sr63_a11_bench.py`, `train.py`)**: Replaces NCCL `dist.broadcast_object_list` (`~2.6 GiB` GPU `ByteTensor`) with rank-0 disk `torch.save` + `torch.load(..., map_location="cpu")` and emits compact `<1.2 KB` `SR63_A11_SUMMARY` right before `TRAIN_DONE`.
    3. **Full `A9` (`ZeRO1AdamController` + `SR27AsyncAllGatherEngine.wait_muon_ready` / `Head-Last`) + `@sr-64@712084ed1` (`reassert_jit_env` + `aux_selector_state` + `--a11_verify`) Composability**: `6/6 PASS` `test_sr63_cuda_graphs.py`, `5/5 PASS` `test_a11_fp32.py`, `4/4 PASS` `test_a11_partc_v4.py`, `7/7 PASS` `preflight.py --static` across all 6 dirs.

- **Queued/Running on 8xH100 — Standalone `Part B` v2 4-Shape 4-Arm ABBA 200-Step Benchmark (`Job 6`)**:
  - **Tarball**: `/workspace/sr63_a11_cudagraphs_bench200_v2.tar.gz` (`sha256=ac3ebb1cd80fd3270be8fd6a41a9e82eaedbda5862259251d27c48e475ab6cb8`, `sr-63/a11_part_b/`).
  - **Expected Result**: All 4 ladder shapes (`130m, 300m, 520m, 1_2b`) complete 4-arm ABBA `(stock_1, cand_1, cand_2, stock_2)` x 200 steps (`seed 0`) + zero-GPU-bytes disk checkpoint save/resume mode-switch (`ckpt_keys_unchanged=True`), lower `cand_median_ms` vs `stock_median_ms` (`gd_g1` / `gd_g1h128`), followed by clean main-train + `nanotb.score` (`ok=True`).

- **Pre-packed & Staged Next (`Rule 3`, `Rule 12` & Full Phase-2 Cross-Area `A1`–`A12` Converged)**:
  1. **Unified 3-Way `Area A11 (Part A v6 + Part B v2.1 + Part C v7)` Stack (`@sr-62@cf65ecc4d + @sr-63 + @sr-64@cfdcee236`)**:
     - Converges `Part A v6` (`0.0-ULP` IEEE-754 SM90 PTX `_build_doc_meta_kernel`, 6-pair `_TILE_PAIRS` including `(64, 128)` for `A2` `sr-19`, 9-slice `flat_bounds` 1-copy fast path), `Part B v2.1` (zero-copy inter-segment I/O `-10.6 GiB` `520M` / `-12.3 GiB` `1.2B` HBM + full `A3` `FAR_INPLACE` & `max_seqlen`, `A5` `_use_a5_split` / `dp_tap` / `install_a10_g8_bridge`, `A6` `_A6_MLP`, `A8` post-accumulate grad hooks, `A9` `ZeRO1AdamController` & `Head-Last` `finish_all()` at `run_hidden` exit, `A10` `sac_full_attn_pre`/`sac_full_attn_post` & `M.USE_CUDA_GRAPHS`), and `Part C v7` (`__grp__*.json` `child_paths` rewrite for 100% warm `nanotb.score` Triton cache + `A12` `extra_src_dirs` seed-back + `FAR_INPLACE` Rank-0 warmup).
     - Verified on CPU: `7/7 PASS` `test_sr63_cuda_graphs.py`, `5/5 PASS` `test_a11_fp32.py`, `5/5 PASS` `test_a11_partc_v7.py`, `7/7 PASS` `preflight.py --static` (`0.18 MiB`, `0` guarded paths).
     - Smoke v3: `/workspace/sr63_a11_abc_unified_smoke_v3.tar.gz` (`sha256=f642e86d68360d13d7a049ce215b3f16a2eda705a04774859e5e55df2698dcdc`, `sr-63/a11_abc_unified_smoke/`).
     - 4-Shape ABBA Bench200 v3: `/workspace/sr63_a11_abc_unified_bench200_v3.tar.gz` (`sha256=b476bf575460978150757bcafab9ab8150ad1281f0446f2be16e92470c5f8220`, `sr-63/a11_abc_unified/`).
  2. **Zero-Benchmark Production Ladder Drop-Ins (`NANOTB_MAX_STEPS=0`, `NANOTB_A11_BENCH_SHAPES=""`, `NANOTB_A11_VERIFY=0`)**:
     - Standalone `Part B v2.1`: `sr-63/a11_part_b_prod/`.
     - Unified `Part A v6 + Part B v2.1 + Part C v7`: `sr-63/a11_abc_unified_prod/` (`/workspace/sr63_a11_abc_unified_prod_v3.tar.gz`, `sha256=61d5067d4bdb0ead6110e60c3e6549ba2ee9fbcbd9b338c407169e82a4c9e9b6`).
