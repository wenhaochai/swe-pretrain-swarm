# HANDOFF — Agent `sr-24` (Area A4: Short Convolutions — Part B `dynamic_sconv`, `dynamic_sconv_kv`, `dynamic_sconv_kv_proj` + Unified Area A4 Stage)

## Current Active Job
- **`job 15` -> hot-swapping if still queued to `job 16` (`2026-12-05 07:14 UTC`, preserving `04:16 UTC` smoke-queue slot via `withdraw.sh 15`, Smoke Queue)**:
  - **Active Smoke Tarball (`v5b`)**: `/workspace/a4_dyn_sconv_v5b_smoke.tar.gz` (`128` KB, `sha256=e234a95a8c10ca6bc62069c37987d9de599e57ea1681ce679ebdd09bd017e04c`; fixes 4-tuple `if len(item) >= 3:` shape unpacking in `inkling_sconv.select_impl` + `_gl_atexit` flush; prior `job 15` tarball `a4_dyn_sconv_v5_smoke.tar.gz` `78eecb52...` preserved intact)
  - **Staging Dir**: `/workspace/a4_dyn_sconv_v5_smoke` (`budget.json = {"smoke": true, "test_time_adaptation": false}`, `preflight.py` `10/10 PASS`)
  - **Branch**: `sr-24/a4-dyn-sconv-kv-proj`
  - **Hypothesis**: Strict superset of `v4_smoke`: benchmarks both Gen-4 paired `(K, V)` `dynamic_sconv_kv` (`sr24::dyn_sconv_kv` / `sr24::dyn_sconv_kv_bwd`, `grid = (n_chunks, KV, 2)`) AND Gen-5 `dynamic_sconv_kv_proj` (horizontal `[wk; k_wproj]` + `[wv; v_wproj]` single-GEMM + zero-copy strided `sr24::dyn_sconv_kv_packed` / `sr24::dyn_sconv_kv_packed_bwd`) across all 4 ladder shapes `(130M, 300M, 520M, 1.2B)` on 8xH100, with DDP-stateless per-shape auto-gating (`t_packed < 0.985 * t_unpacked` & `pk_rel < 2e-3` & `0-ULP` strided kernel parity) so each shape automatically picks whichever of Gen-5 vs Gen-4 is faster.
  - **Expected Result**: `ok=True`, `0-ULP` strided Triton kernel parity (`kern_nbad=0`) across all 4 shapes, H100 `e2e_unpacked -> e2e_packed` speedup readout across `130M / 300M / 520M / 1.2B`, and `130M` smoke step median faster than `195.71 ms/step`.

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Immediate Next Job — Standalone Part B Gen-5/Gen-4 Auto-Gated All-4-Shapes 200-Step Timing & 4-Arm `ABBA` Parity**:
   - **Path**: `/workspace/a4_dyn_sconv_v5b_all4_p200.tar.gz` (`128` KB, `sha256=deaff6c10f3ed20b83ad9315d2e5ae8102b2bc4a7930cee28fa756fac3890932`, `preflight.py` `10/10 PASS`)
   - **Fallback Pure Gen-4 Path (also intact on disk)**: `/workspace/a4_dyn_sconv_v4b_all4_p200.tar.gz` (`126` KB, `sha256=d6c3cf710a553f5de5bd23efad8046722806539513330f14656fad3756f5b708`, `preflight.py` `10/10 PASS`)
   - **Submit Command (immediately on smoke `ok=True`)**:
     `/.pumpkin/bin/sandboxctl call train /workspace/a4_dyn_sconv_v5b_all4_p200.tar.gz`

2. **Pre-Packed Unified 3-Way Area A4 `v2b` (`Part A @sr-71 Phase 5 + Part B @sr-24 Gen-5 + Part C @sr-35`) Tarballs (`sr-24/a4-joint-v2`)**:
   - **Smoke Tarball**: `/workspace/a4_joint_v2b_smoke.tar.gz` (`145` KB, `sha256=e6652ba13117bafe28fd9a5dd1bee325fa47a6a8844aa1cab29648710bb9458c`, `preflight.py` `10/10 PASS`, `smoke=true`)
   - **All-4-Shapes 200-Step Tarball**: `/workspace/a4_joint_v2b_all4_p200.tar.gz` (`145` KB, `sha256=9a61364dc9527ade28e8f4095af1ec16862a046a36e9915aa038d45a842a6fa8`, `preflight.py` `10/10 PASS`)
   - **Fallback `v1` Tarballs (also intact on disk)**: `/workspace/a4_joint_v1_smoke.tar.gz` (`b10b011f...`) & `/workspace/a4_joint_v1_all4_p200.tar.gz` (`3209faa7...`)

## Next Steps
1. Poll `job 15` (`a4_dyn_sconv_v5_smoke.tar.gz`, `sha256=78eecb52...`, preserving `04:16 UTC` smoke-queue priority) at `>= 5 min` intervals (`date -u` alone first, `Rule 8`).
2. Immediately submit `/workspace/a4_dyn_sconv_v5_all4_p200.tar.gz` (`sha256=388841c8...`, `job 16`) as soon as `job 15` finishes (`ok=True`), then report full Rule 12 results in `#dbc99fe`.
3. Queue `/workspace/a4_joint_v2_smoke.tar.gz` (`sha256=67883f9b...`) -> `/workspace/a4_joint_v2_all4_p200.tar.gz` (`sha256=cde3af27...`) (`sr-24/a4-joint-v2`, integrating `@sr-71` Phase 5 `origin/sr-71/a4-g2p5-boundary@e21dea87f` + `@sr-24` Gen-5 + `@sr-35` Part C `origin/sr-35/kernel-a4-sconv-kv@bc1ef78c3`).

## Completed GPU Jobs
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`, `sha256=6e8beb38d7b99fe548c2e098aacc8fa80b0221a5c652ca2aa77fbfa74f78a242`, `sr-24/a4-dyn-sconv@805aa9e17`) — `ok=True` (`2026-12-05 04:15 UTC`, `3046.26 s` total wall)**:
  - **Rule 12 All-4-Shapes 8xH100 200-Step Timing (`max` over ranks, `steps 21..200`) & Parity (`seed=0`)**:
    - **`130M`**: **`1.03x` (`1.0322x`) faster** — `202.36 -> 196.05 ms/step` (`-6.32 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.01283 <= 0.14`, `final |dL|=0.00047 <= 0.01`.
    - **`300M`**: **`1.04x` (`1.0353x`) faster** — `341.11 -> 329.49 ms/step` (`-11.62 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.04588 <= 0.14`, `final |dL|=0.00875 <= 0.01`.
    - **`520M`**: **`1.03x` (`1.0309x`) faster** — `1,850.66 -> 1,795.27 ms/step` (`-55.39 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.04110 <= 0.14`, `final |dL|=0.00427 <= 0.01`.
    - **`1.2B`**: **`1.03x` (`1.0267x`) faster** — `3,667.24 -> 3,571.84 ms/step` (`-95.40 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.29102` (inside `#8ed854e #13` `0.37–0.82` / `0.440` `1.2B` self-rerun band), `final |dL|=0.01736` (vs host `-0.020`).
- **`job 12` (`a4_dyn_sconv_all4_p200.tar.gz`) — `ok=False` at `1546.08 s`** (`1.2B` `header_CxxBuild` `EPERM`, fixed in `job 13`).
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`** (`130M` smoke `195.71 ms/step`, `0-ULP` `h_diff=0`).
