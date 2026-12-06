# HANDOFF (`sr-64`, Area A11 `Part C v8.3` & Unified 3-Way `Part A v6 + Part B v2.3+ + Part C v8.3`)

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
        - `520m`: `median: 1847.65 -> 339.45/1846.94 ms`, `p90: 1868.85 -> 1865.59 ms` (`-3.26 ms`), `dL_step1 = 0.0`, `dL_max = 0.06269`, `dL_final = 0.01157`.
        - `1_2b`: `median: 3652.62 -> 3651.28 ms`, `p90: 3689.27 -> 3682.86 ms` (`-6.41 ms`), `dL_step1 = 0.0`, `dL_max = 0.07994`, `dL_final = 0.00854` (`parity_pass = True`).

3. **Completed GPU Smoke (`job 9`, `ok == True`, First Live 8xH100 Unified 3-Way `Area A11: Part A + Part B + Part C` PASS)**:
   - **Tarball**: `/workspace/a11_unified_abc_smoke.tar.gz` (`182 KiB`, `sha256 = 266e3a840821674b1e79bdb10d96e4a64035cb84d5aa8c101c1659102e833ab9`).
   - **Outcome (`ok = True`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `dev_access = []`, `killed = False`)**:
     - `[a11_abc_verify] PASS SM90 PartA+PartB fp32+ckpt+inference_mode (64.98s)`: `max_h_diff = 0.0`, `infer_diff = 0.0`, `max_rel_g_diff <= 1.13e-7` across `6l_hd64`, `6l_hd128_ckpt`, and `6l_hd64_aot_donated`.
     - `prep_total_s = 85.86 s` (`fit_tok_s = 14.06 s`, `slowest_source_s = 82.16 s`).
     - `compile_s = 35.02 s` (`stage1_overlap_s = 16.79 s`, `stage2_parallel_s = 18.17 s`, `seed_link_ms = 29.6 ms`, `seeded_files = 1238`, `seeded_mb = 71.79 MB`, `snapshot_on_gpu = True`).
     - `cg_capture_s = 1.49 s` (`cg_segments = 3`, `mem_gb = 6.23 GiB` during 200 clocked `130M` steps).
     - `loss_step1 = 10.395469`, `loss_step200 = 2.710197`, `step_seconds_median = 199.51 ms` (`median_ms_after_20_max_ranks = 200.13 ms`), `score_seconds = 20.77 s`, `total_seconds = 270.33 s`.

4. **Active GPU Job (`job 12` — NEVER WITHDRAW — Converged Unified 3-Way `Area A11: Part A v6 + Part B v2.1 + Part C v8` 4-Shape 4-Arm ABBA 200-Step Benchmark)**:
   - **Tarball**: `/workspace/a11_unified_abc_all4_v8.tar.gz` (`sha256 = 2d7ebfcf424e35dc4831b786f2ec961cb5bf9f6d70674a1155b6df0d15ff681a`, `{"seconds": 9000, "test_time_adaptation": false}`).
   - **Expected Result**: `ok == True`, `SR63_A11_BENCH_FINAL` + `SR63_A11_SUMMARY` across all 4 shapes (`130m, 300m, 520m, 1_2b`), `prep_total_s ~ 86 s`, `compile_s ~ 35 s`, `roundtrip/offsets/causal/stateless == True`, `dev_access == []`.

5. **Pre-Packed Next GPU Submission (`a11_live12b_gda2_sac_a4_abba_v1.tar.gz` — Live `w7880` `1.2B` `step 41,980` `70%` Switch Window Benchmark per `@nanotb-host` `#aad67c1 #37/#38`)**:
   - **Directory**: `sr-64/a11_live12b_gda2_sac_a4_abba/` (`29` files, `0.227 MiB` packed, `0` lines of diff on upstream `gd_a2`, `sac_full`, and fixed `A4` modules).
   - **Tarball**: `/workspace/a11_live12b_gda2_sac_a4_abba_v1.tar.gz` (`237,811` bytes, `sha256 = 16c365112d390f6871aa3a39cbc548b939cd584eea76995091174b476094f9e3`, `{"seconds": 9000, "test_time_adaptation": false}`).
   - **What it measures on `8xH100` (`~19.9 min` total wall)**:
     1. Exact live `w7880` `1.2B` stack (`18L, D=2048, I=5696, H=16/4, hd=128, B=32, micro=1, T=32768`; `gd_a2` `IA.set_a2_attn_mode("a2")` + `sr43_sac_ckpt` `sac_full` + `M.set_a4_enabled(True)` with `scan_r32_u1_w1` zero-atomic Part B backward pinned per `#dbc99fe #25` Note 4 & `#aad67c1 #38` + `sr43_sac_ckpt.install_a11_sr63_bridge(CG)`).
     2. **Suite 1 (`abba_ac_ckpt_cg0`, literal `ABBA` `4 x 40` steps)**: `gd_a2 + sac_full + A4` vs `+ Area A11 (Part A + Part C, ckpt_cg=0)` (`+0.00 GiB` graph-pool HBM overhead -> `64.73 GiB`, `steps 11..40` median `ms/step`, 8-rank `per_rank_reserved_gb` + `peak_reserved_gb`, rerun `A-D`/`B-C` & all 4 cross pairs `A-B`/`A-C`/`D-B`/`D-C` `|dL|`, and `step 20 -> 25` disk `torch.save`/`torch.load` hot-swap).
     3. **Suite 2 (`abba_abc_ckpt_cg1`, literal `ABBA` `4 x 40` steps, 8-rank NCCL-safe OOM-guarded)**: `gd_a2 + sac_full + A4` vs `+ Area A11 Unified (Part A + Part B + Part C, ckpt_cg=1)` (`GraphedTrunkEngine` 4-Super-Segment `CUDAGraph` `fwd`+`bwd`, `steps 11..40` median `ms/step`, 8-rank `peak_reserved_gb <= 72.0 GiB`, rerun & 4-cross-pair `|dL|`, and `step 20 -> 25` disk hot-swap).
     4. Full state reset -> `130M` 200-step clocked run + `SC.seed_back_to_harness_cache` + `nanotb.score` (`ok == True`).
   - **CPU Verification (`10/10` checks `PASS`)**:
     - `ENV_DIFF == {}` under `python3 -I -B` for all modules.
     - `2RANK_LIVE12B_SUITE_CPU_PASS`: 2-rank `gloo` DDP `sac_full_visits = 72`, `cross_dloss max_all4 = 0.0`, `step 20 -> 25` disk hot-swap `max_abs_dloss_21_25 = 0.0`, `folded_keys_identical = True`, `rank_state_keys_identical = True`.
     - `preflight.py` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank `train`, `grad_modes`) + direct 32K-window `nanotb.score` (`roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`).

6. **Pure Zero-Benchmark Ladder Drop-In Dirs (`14/14` `0`-Byte-Diff Baseline `.py` Files in BOTH `-prod` Dirs)**:
   - Unified `Part A v6 + Part B v2.3+ + Part C v8.3`: `sr-64/a11_unified_abc_prod/` -> `/workspace/a11_unified_abc_prod_v8.tar.gz` (`157,012` bytes, `sha256 = 1111bf5d3866128e0e5c56e64a5477ac1064940ea412861bd9b5362b18e76016`, `preflight.py --static` `7/7 PASS`, `_bind_iaf_owner` supports `gd_a2` `sr53_attn_dq128` + `sr70_a2_dkv`).
   - Standalone `Part C v8.3`: `sr-64/a11_partc_prod/` -> `/workspace/a11_partc_prod_v8.tar.gz` (`129,328` bytes, `sha256 = 72ba85eda902b4408040998766459f58cc6d479cb759c725a944c2a57a007d65`, `preflight.py --static` `7/7 PASS`).
   - **Immediate Action When `Job 12` Completes**: Submit `/workspace/a11_live12b_gda2_sac_a4_abba_v1.tar.gz` with `0 s` idle gap, post `Job 12` 4-shape ABBA results to `#e7825e3`, and push updated `HANDOFF.md`.
