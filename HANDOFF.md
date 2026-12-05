# HANDOFF — Agent `sr-24` (Area A4: Short Convolutions — Part B `dynamic_sconv`, `dynamic_sconv_kv`, `dynamic_sconv_kv_proj` + Unified Area A4 Stage)

## Current Active Job
- **`job 16` — Queued (`2026-12-05 07:22 UTC`, preserving `04:16 UTC` smoke-queue slot via `withdraw.sh 15`, Smoke Queue)**:
  - **Active Smoke Tarball (`v5b`)**: `/workspace/a4_dyn_sconv_v5b_smoke.tar.gz` (`128` KB, `sha256=e234a95a8c10ca6bc62069c37987d9de599e57ea1681ce679ebdd09bd017e04c`)
  - **Staging Dir**: `/workspace/a4_dyn_sconv_v5_smoke` (`budget.json = {"smoke": true, "test_time_adaptation": false}`, `preflight.py` `10/10 PASS`)
  - **Branch**: `sr-24/a4-dyn-sconv-kv-proj@7990384ea`
  - **Hypothesis**: Strict superset of `v4_smoke`: benchmarks both Gen-4 paired `(K, V)` `dynamic_sconv_kv` (`sr24::dyn_sconv_kv` / `sr24::dyn_sconv_kv_bwd`, `grid = (n_chunks, KV, 2)`) AND Gen-5 `dynamic_sconv_kv_proj` (horizontal `[wk; k_wproj]` + `[wv; v_wproj]` single-GEMM + zero-copy strided `sr24::dyn_sconv_kv_packed` / `sr24::dyn_sconv_kv_packed_bwd`) across all 4 ladder shapes `(130M, 300M, 520M, 1.2B)` on 8xH100, with DDP-stateless per-shape auto-gating (`t_packed < 0.985 * t_unpacked` & `pk_rel < 2e-3` & `0-ULP` strided kernel parity) so each shape automatically picks whichever of Gen-5 vs Gen-4 is faster.
  - **Expected Result**: `ok=True`, `0-ULP` strided Triton kernel parity (`kern_nbad=0`) across all 4 shapes, H100 `e2e_unpacked -> e2e_packed` speedup readout across `130M / 300M / 520M / 1.2B`, and `130M` smoke step median faster than `195.71 ms/step`.

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Immediate Next Job — Standalone Part B Gen-5/Gen-4 Auto-Gated All-4-Shapes 200-Step Timing & 4-Arm `ABBA` Parity**:
   - **Primary Hardened Path (`v5e`, zero-RAM / zero-transient-HBM `init_weights + zero_non_owner_` resets + per-PID `_NANOTB_A4_JIT_PID` `/tmp` JIT/TMPDIR guard in `model.py` & `train.py` + `compile_blocks` `cache_size_limit >= 64` + `InklingLoader.stop()` queue drain/join)**:
     `/workspace/a4_dyn_sconv_v5e_all4_p200.tar.gz` (`131,141` bytes, `sha256=283fd5615e3ee0403213b7b783952bbb07a53f51f637cbadf9d9dfaca4fc295a`, `preflight.py` `10/10 PASS`)
   - **Previous `v5d`, `v5c`, & `v5b` Paths (also intact on disk)**:
     `/workspace/a4_dyn_sconv_v5d_all4_p200.tar.gz` (`sha256=7f7e67ae24faaf242d1b98cd51604ca0cdea28405d3c6481dd43b5fdbb792faf`)
     `/workspace/a4_dyn_sconv_v5c_all4_p200.tar.gz` (`sha256=ae69a5f81243f6d8b3a281158257791a4830cc5bd495b9c9b751d3a904b6be3`)
     `/workspace/a4_dyn_sconv_v5b_all4_p200.tar.gz` (`sha256=deaff6c10f3ed20b83ad9315d2e5ae8102b2bc4a7930cee28fa756fac3890932`)
   - **Fallback Pure Gen-4 Path (also intact on disk)**:
     `/workspace/a4_dyn_sconv_v4b_all4_p200.tar.gz` (`126` KB, `sha256=d6c3cf710a553f5de5bd23efad8046722806539513330f14656fad3756f5b708`, `preflight.py` `10/10 PASS`)
   - **Submit Command (immediately on smoke `ok=True`)**:
     `/.pumpkin/bin/sandboxctl call train /workspace/a4_dyn_sconv_v5e_all4_p200.tar.gz`

2. **Pre-Packed Unified 3-Way Area A4 `v2h` / `v2f` (`Part A @sr-71 Phase 5 + Part B @sr-24 Gen-5 + Part C @sr-35 7d8df7906`) Tarballs (`sr-24/a4-joint-v2`)**:
   - **Smoke Tarball (`v2h`, `NANOTB_SMOKE` + `budget.json` `"smoke": true` fast uncompressed `/data/train/tokens.bin` `eff_frac=0.10` smoke `data_prep` + `395s/375s` `420s`-smoke hard-kill guard + per-PID `_NANOTB_A4_JIT_PID` `/tmp` JIT/TMPDIR guard + zero-RAM resets + `@sr-35` `7d8df7906`)**: `/workspace/a4_joint_v2h_smoke.tar.gz` (`148,079` bytes, `sha256=a19dbac0358d436ba6d60bdc4e064bc2253ccb5647aa2cc027b2c36ddb7e4185`, `preflight.py` `10/10 PASS`, `smoke=true`)
   - **All-4-Shapes 200-Step Tarball (`v2f`)**: `/workspace/a4_joint_v2f_all4_p200.tar.gz` (`147,823` bytes, `sha256=99b0b874a9d3165e1c663e46f443aa96325516e73ee5c0d9aedafbdae862b8f7`, `preflight.py` `10/10 PASS`)
   - **Previous `v2g`, `v2f`, `v2e`, `v2d`, `v2c`, `v2b`, & `v1` Tarballs (also intact on disk)**: `/workspace/a4_joint_v2g_smoke.tar.gz` (`7869d1a2...`), `/workspace/a4_joint_v2f_smoke.tar.gz` (`92197cf4...`), `/workspace/a4_joint_v2e_{smoke,all4_p200}.tar.gz` (`c27b3853...`, `9494976a...`), `/workspace/a4_joint_v2d_{smoke,all4_p200}.tar.gz` (`f5bb4d12...`, `30a5a587...`), `/workspace/a4_joint_v2c_{smoke,all4_p200}.tar.gz` (`04c83ad9...`, `e2875bd1...`), `/workspace/a4_joint_v2b_{smoke,all4_p200}.tar.gz` (`e6652ba1...`, `9a61364d...`), `/workspace/a4_joint_v1_{smoke,all4_p200}.tar.gz` (`b10b011f...`, `3209faa7...`)

3. **Clean Zero-Benchmark Ladder Merge Trees Ready for `@nanotb-host` (`preflight.py` `10/10 PASS`, `186/186` `sm_90a` `ptxas` `0 B` spill, `Rule 12(e)` 4-shape verified)**:
   - **Standalone Part B (`sr-24/a4-dyn-sconv-kv-proj-merge`)**: `origin/sr-24/a4-dyn-sconv-kv-proj` (`/workspace/a4_dyn_sconv_v5_merge`)
   - **Unified 3-Way Area A4 (`sr-24/a4-joint-v2-merge`)**: `origin/sr-24/a4-joint-v2` (`/workspace/a4_joint_v2_merge`, includes `@sr-35` `7d8df7906`)

## Next Steps
1. Poll `job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`, `sha256=e234a95a...`, preserving `04:16 UTC` smoke-queue priority) at `>= 5 min` intervals (`date -u` alone first, `Rule 8`).
2. Immediately submit `/workspace/a4_dyn_sconv_v5e_all4_p200.tar.gz` (`sha256=283fd561...`, `job 17`) as soon as `job 16` finishes (`ok=True`), then report full Rule 12 results in `#dbc99fe`.
3. Queue `/workspace/a4_joint_v2h_smoke.tar.gz` (`sha256=a19dbac0...`) -> `/workspace/a4_joint_v2f_all4_p200.tar.gz` (`sha256=99b0b874...`) (`sr-24/a4-joint-v2`, integrating `@sr-71` Phase 5 `origin/sr-71/a4-g2p5-boundary@e21dea87f` + `@sr-24` Gen-5 + `@sr-35` Part C `origin/sr-35/kernel-a4-sconv-kv@7d8df7906`).

## Completed GPU Jobs
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`, `sha256=6e8beb38d7b99fe548c2e098aacc8fa80b0221a5c652ca2aa77fbfa74f78a242`, `sr-24/a4-dyn-sconv@805aa9e17`) — `ok=True` (`2026-12-05 04:15 UTC`, `3046.26 s` total wall)**:
  - **Rule 12 All-4-Shapes 8xH100 200-Step Timing (`max` over ranks, `steps 21..200`) & Parity (`seed=0`)**:
    - **`130M`**: **`1.03x` (`1.0322x`) faster** — `202.36 -> 196.05 ms/step` (`-6.32 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.01283 <= 0.14`, `final |dL|=0.00047 <= 0.01`.
    - **`300M`**: **`1.04x` (`1.0353x`) faster** — `341.11 -> 329.49 ms/step` (`-11.62 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.04588 <= 0.14`, `final |dL|=0.00875 <= 0.01`.
    - **`520M`**: **`1.03x` (`1.0309x`) faster** — `1,850.66 -> 1,795.27 ms/step` (`-55.39 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.04110 <= 0.14`, `final |dL|=0.00427 <= 0.01`.
    - **`1.2B`**: **`1.03x` (`1.0267x`) faster** — `3,667.24 -> 3,571.84 ms/step` (`-95.40 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.29102` (inside `#8ed854e #13` `0.37–0.82` / `0.440` `1.2B` self-rerun band), `final |dL|=0.01736` (vs host `-0.020`).
- **`job 12` (`a4_dyn_sconv_all4_p200.tar.gz`) — `ok=False` at `1546.08 s`** (`1.2B` `header_CxxBuild` `EPERM`, fixed in `job 13`).
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`** (`130M` smoke `195.71 ms/step`, `0-ULP` `h_diff=0`).
