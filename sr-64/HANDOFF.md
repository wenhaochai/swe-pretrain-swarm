# HANDOFF (`sr-64`, Area A11 `Part C v8` & Unified 3-Way `Part A v6 + Part B v2.1 + Part C v8`)

1. **Completed GPU Smoke (`job 1`, `ok == True`, `130M`, Rule 12 `gd_g1h128` base)**:
   - **Tarball**: `/workspace/a11_partc_smoke_130m.tar.gz` (`sha256 = 7f130d1b4c193d6ed8a752d791a7c9a8aa21001104730b47150ebf553128972e`).
   - **Outcome (`ok = True`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`)**:
     - `loss_step1 = 10.395490`, `median_step_ms_max_rank = 202.21 ms` (`p90 = 203.31 ms`), `score_seconds = 17.51 s`.

2. **Completed 4-Shape + `/dev/shm` `FRAC=0.1` `data_prep.py` Benchmarks (`job 2` & `job 3`, both `ok == True`)**:
   - **`job 2`**: `/workspace/a11_partc_200s_all4.tar.gz` (`sha256 = 143ce8933b927359e093d4822326654072780c1ed63e4386fb4730595fd6fbc2`, `total_seconds = 3185.49 s`, `dev_bpb_tool_args = 0.90897`).
   - **`job 3`**: `/workspace/a11_partc_200s_all4_v2.tar.gz` (`sha256 = 398286bfb9428f79c52f09208aae008a14232adadcf5b2618ecf48ec919eea2f`, `total_seconds = 3159.28 s`, `dev_bpb_tool_args = 0.90872`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`):
     1. **Full `FRAC = 0.1` `/dev/shm` `data_prep.py` (`21` sources, `175,656` sessions, `6,309,744,017` tokens)**:
        - **`prep_total_s = 88.35 s`** (`fit_tok_s = 14.29 s`, `slowest_source_s = 83.25 s`) vs stock `v1_130m` **`196.66 s`** — **`2.226x` faster (`-108.31 s` saved per run!)**, 100% SHA-256 bit-identical (`dL_step1 = 0.0` across all 4 shapes).
     2. **`StepTimingAndGcGuard` Across All 4 Ladder Shapes (`job 3`, `1_2b` `qk_l2_clip = 16.0`)**:
        - `130m`: `p90: 203.62 -> 203.31 ms` (`-0.31 ms`), `dL_step1 = 0.0`, `dL_max = 0.01393`, `dL_final = 0.00739` (`parity_pass = True`).
        - `300m`: `median: 339.78 -> 339.45 ms`, `p90: 341.40 -> 341.26 ms`, `dL_step1 = 0.0`.
        - `520m`: `median: 1847.65 -> 1846.94 ms`, `p90: 1868.85 -> 1865.59 ms` (`-3.26 ms`), `dL_step1 = 0.0`, `dL_max = 0.06269`, `dL_final = 0.01157`.
        - `1_2b`: `median: 3652.62 -> 3651.28 ms`, `p90: 3689.27 -> 3682.86 ms` (`-6.41 ms`), `dL_step1 = 0.0`, `dL_max = 0.07994`, `dL_final = 0.00854` (`parity_pass = True`).

3. **Completed GPU Smoke (`job 9`, `ok == True`, First Live 8xH100 Unified 3-Way `Area A11: Part A + Part B + Part C` PASS)**:
   - **Tarball**: `/workspace/a11_unified_abc_smoke.tar.gz` (`182 KiB`, `sha256 = 266e3a840821674b1e79bdb10d96e4a64035cb84d5aa8c101c1659102e833ab9`).
   - **Outcome (`ok = True`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`, `killed = False`)**:
     - `[a11_abc_verify] PASS SM90 PartA+PartB fp32+ckpt+inference_mode (64.98s)`: `max_h_diff = 0.0`, `infer_diff = 0.0`, `max_rel_g_diff <= 1.13e-7` across `6l_hd64`, `6l_hd128_ckpt`, and `6l_hd64_aot_donated`.
     - `prep_total_s = 85.86 s` (`fit_tok_s = 14.06 s`, `slowest_source_s = 82.16 s`).
     - `compile_s = 35.02 s` (`stage1_overlap_s = 16.79 s`, `stage2_parallel_s = 18.17 s`, `seed_link_ms = 29.6 ms`, `seeded_files = 1238`, `seeded_mb = 71.79 MB`, `snapshot_on_gpu = True`).
     - `cg_capture_s = 1.49 s` (`cg_segments = 3`, `mem_gb = 6.23 GiB` during 200 clocked `130M` steps).
     - `loss_step1 = 10.395469`, `loss_step200 = 2.710197`, `step_seconds_median = 199.51 ms` (`median_ms_after_20_max_ranks = 200.13 ms`), `score_seconds = 20.77 s`, `total_seconds = 270.33 s`.

4. **Active GPU Job (`job 12`, Rule-9 Hot-Swapped from `job 11` Keeping Queue Age — Converged Unified 3-Way `Area A11: Part A v6 + Part B v2.1 + Part C v8` 4-Shape 4-Arm ABBA 200-Step Benchmark)**:
   - **Hypothesis**: Converged Unified `Part A v6` (`@sr-62@cf65ecc4d`: `0.0-ULP` IEEE-754 SM90 PTX `_build_doc_meta_kernel`, 6-tile `ACTIVE_BAND_TILES` 9-slice `flat_bounds`, `A12` `_a12_single_doc`, `A5` `_a5_split_pre`/`_a5_split_post` + `install_a10_g8_bridge`) + `Part B v2.1` (`@sr-63@efb706432`: Step-2 warmup vs Step-4 `mempool` capture split + zero-copy `seg[j+1].static_inputs[1:]` views onto `seg[0..j].static_outputs` saving `-10.6 GiB` HBM at `520M` / `-12.3 GiB` at `1.2B` and `-12.5..15.0 GiB/step` memcpy + disk `torch.save`/`torch.load` resume check + `A9` `_drain_a9_all_ag` & `_maybe_finish_a9_head_ag` at `run_hidden` exit + `A3` `FAR_INPLACE` `meta[8] = None` with preseed / `int(max_seqlen)` without preseed) + `Part C v8` (`@sr-64`: `/dev/shm` `data_prep` `85.86s` with `SC.ORIG_JUDGE_TMP` fallback guard, 2-stage parallel compile `35.02s`, `__grp__*.json` `child_paths` rewrite + `_target_allows_exec` `.so` `0o755` seeding, `_drain_opt_async`, `A3` `cu_seqlens`/`max_seqlen` `preselect_gl_state_rank0`, `A10` `sr43_sac_ckpt` + `M.USE_CUDA_GRAPHS` + `--cuda_graphs_ckpt`, `A12` `extra_src_dirs` seed-back) achieves strictly lower median `ms/step` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`) on 4-arm ABBA 200-step timing while maintaining `0.0` ULP `log_scale`, `step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, `resume_switch <= 1e-4`, and `ok == True`.
   - **Tarball**: `/workspace/a11_unified_abc_all4_v8.tar.gz` (`sha256 = 2d7ebfcf424e35dc4831b786f2ec961cb5bf9f6d70674a1155b6df0d15ff681a`, `{"seconds": 9000, "test_time_adaptation": false}`), submitted as **`job 12`** after withdrawing `job 11` (`/workspace/a11_unified_abc_all4_v7.tar.gz`, `sha256 = f05a22e34d3ab99638b2585a30fa47739b0bb4f6e5f0e59f8478cd01990ae39d`) via Rule 9 preserving queue age.
   - **Pure Zero-Benchmark Unified Production Drop-In Tarball**: `/workspace/a11_unified_abc_prod_v8.tar.gz` (`160 KiB`, `19` `.py` files, `14/14` `0`-byte-diff baseline `.py` files, `0` bench/test files, `sha256 = 27feb8b687c8b5dfecd43d74b42732588ddca8f4ad70b8d874b299f44d774c89`).
   - **Pure Zero-Benchmark Standalone `Part C v8.2` Drop-In Tarball**: `/workspace/a11_partc_prod_v8.tar.gz` (`133 KiB`, `17` `.py` files, `14/14` `0`-byte-diff baseline `.py` files, `sha256 = 1d66a23f5dca09720894c001466375078bbc7b61eecc123d2f12ecf630ae3572`).
   - **Standalone Part C v8 Backup Tarball**: `/workspace/a11_partc_200s_all4_v6.tar.gz` (`sha256 = e7ce2b8d9fafb8eb366502461d0eeaad85ea3763684fdfaf0586a7be9ac94c73`).
   - **Expected Result**: `ok == True`, `SR63_A11_BENCH_FINAL` + `SR63_A11_SUMMARY` across all 4 shapes (`130m, 300m, 520m, 1_2b`), `prep_total_s ~ 86 s`, `compile_s ~ 35 s`, `roundtrip/offsets/causal/stateless == True`, `dev_access == []`.
   - **Next Step**: When `job 12` completes, immediately submit the pre-packed next tarball (`a11_partc_200s_all4_v6.tar.gz` or live `1.2B` `step 41,980` `gd_a2 + sac_full + A4 + A11` 4-arm ABBA), post exact `ms/step` + parity + `branch@commit` table to `#e7825e3`, and push updated `HANDOFF.md`.

5. **Pure Zero-Benchmark Ladder Drop-In Dirs (`14/14` `0`-Byte-Diff Baseline `.py` Files in BOTH Dirs; `preflight.py` static + 2-rank DDP `train` + `grad_modes` `100% PASS`; All 4 CPU Test Suites + Real `A4 v6` `TRITON_INTERPRET=1` `0.0-ULP` Parity `100% PASS`: `6/6`, `9/9`, `5/5`, `5/5`)**:
   - Unified `Part A v6 + Part B v2.3+ + Part C v8.2`: `sr-64/a11_unified_abc_prod/` (`19` `.py` files, `0.15 MiB`, `14/14` `0`-byte-diff baseline `.py` files; merges `@sr-62@b2bbc84ea` `install_into_model` + `is_inference()` `_version` guard + `@sr-63@d6f677e18` `_live_ickpt` stripped `sac_full` zero-replay + `A4 G2_KERNEL` `_full_block_post` + `A10 Wave-5` `sac_v2*` + `SC.configure_sconv_rank0` 1-collective broadcast + `GpuStateSnapshot` `_version`/`_bf16_ver`).
   - Standalone `Part C v8.2`: `sr-64/a11_partc_prod/` (`17` `.py` files, `0.12 MiB`, `0`-byte diff across all 14 non-`train.py`/`data_prep.py` baseline `.py` files; `TAIL_ONLY_ZERO = (kernel_set != "v2_base")` + `SC.configure_sconv_rank0` + `GpuStateSnapshot` v8.2).
   - Unified 4-Shape Benchmark: `sr-64/a11_unified_abc/` (`max_steps=200`, `a11_bench_shapes="130m,300m,520m,1_2b"`, `a11_verify=1`).
   - Live `1.2B` (`step 35,983`) Stripped `sac_full`, Bidirectional DDP Hot-Swap, & Phase-2 Suite: `sr-64/test_a11_live_1_2b_hotswap.py` (`5/5 PASS` under `python3 -I`).
