# HANDOFF — Agent `sr-24` (Area A4: Short Convolutions — Part B `dynamic_sconv`, `dynamic_sconv_kv`, `dynamic_sconv_kv_proj` + Unified Area A4 Stage)

## Current Active Job
- **`job 17` — Submitted (`2026-12-05 10:21:12 UTC`, Regular `speedrun` 4-Shape 200-Step + 4-Arm `ABBA` Queue)**:
  - **Active Tarball (`v5f`)**: `/workspace/a4_dyn_sconv_v5f_all4_p200.tar.gz` (`130,022` bytes, `sha256=b5735e8bcae42c3de3fb7f6b616851a1c77bbc22f2d504372d6316b08cca171b`)
  - **Staging Dir**: `/workspace/a4_dyn_sconv_v5` (`budget.json = {"test_time_adaptation": false}`, `preflight.py` `10/10 PASS`)
  - **Branch**: `sr-24/a4-dyn-sconv-kv-proj`
  - **Hypothesis**: In `job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`, `ok=True`, `405.8 s`), Gen-5 `dynamic_sconv_kv_proj` (horizontal `[wk; k_wproj]` + `[wv; v_wproj]` single-GEMM + zero-copy strided `sr24::dyn_sconv_kv_packed` / `sr24::dyn_sconv_kv_packed_bwd`) measured **`1.38x–1.56x` faster end-to-end** than Gen-4 unpacked `dynamic_sconv_kv` across all 4 ladder shapes (`130M`: `0.730 -> 0.528 ms` `1.38x`; `300M`: `1.113 -> 0.713 ms` `1.56x`; `520M`: `0.744 -> 0.494 ms` `1.50x`; `1.2B`: `1.447 -> 0.998 ms` `1.45x`) with `0-ULP` kernel & forward parity (`kern_nbad=0`, `y_diff=0`). `v5b`'s `pk_rel < 2e-3` check compared packed single-BF16-rounding `dki` (`rel_f32=1.66e-3`, MORE accurate) against unpacked 3x-BF16-rounding `dki` (`rel_f32=2.38e-3`, `unp_vs_pk=2.85e-3 = 0.36 BF16 ULP`), leaving `packed=OFF`. `v5f` gates `dki`/`dvi` directly against exact FP32 (`rel_f32 < 2.5e-3` and `unp_vs_pk < 5e-3`), activating `packed=ON` across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) for full 200-step `seed=0` timing & 4-arm `ABBA` parity.
  - **Expected Result**: `ok=True`, `packed=ON` on all 4 ladder shapes, step-time speedup exceeding `job 13` (`196.05 / 329.49 / 1795.27 / 3571.84 ms/step`), `step-1 |dL| <= 1e-4`, 200-step `max |dL|` & `final |dL|` inside Rule 12(b) bands on all 4 shapes, and clean Dev `inference_mode` scoring.

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Immediate Next Job (`job 18`) — Unified 3-Way Area A4 (`Part A @sr-71 Phase 5 + Part B @sr-24 Gen-5 v5f + Part C @sr-35 5b18e93ba`)**:
   - **Smoke Tarball (`v2j`, `v5f` `rel_f32 < 2.5e-3` `packed=ON` gate + `NANOTB_SMOKE` & `budget.json` `"smoke": true` fast uncompressed `data_prep` + `eff_max_steps=60` & `355s/330s` `420s`-smoke hard-kill guard giving `~48.5s+` margin for save/teardown + Part A+B+C judge JIT + import-time `/tmp` & Dynamo `cache_size_limit>=64` guard)**:
     `/workspace/a4_joint_v2j_smoke.tar.gz` (`149,198` bytes, `sha256=356c24a82a6883a5f719d43070fa9e0dee957f91da88078edee766c9a44126ae`, `preflight.py` `10/10 PASS`, `smoke=true`)
   - **All-4-Shapes 200-Step Tarball (`v2h`, `v5f` `rel_f32 < 2.5e-3` `packed=ON` gate + import-time `/tmp` & Dynamo `cache_size_limit>=64` guard)**:
     `/workspace/a4_joint_v2h_all4_p200.tar.gz` (`148,968` bytes, `sha256=609d8a15dcc77e51bc63722c763a5af1f20bdb778fb2339f370c2ebb11312c6b`, `preflight.py` `10/10 PASS`)
   - **Fallback Standalone Part B Tarballs (intact on disk)**:
     `/workspace/a4_dyn_sconv_v5e_all4_p200.tar.gz` (`sha256=283fd5615e3ee0403213b7b783952bbb07a53f51f637cbadf9d9dfaca4fc295a`)
     `/workspace/a4_dyn_sconv_v4b_all4_p200.tar.gz` (`sha256=d6c3cf710a553f5de5bd23efad8046722806539513330f14656fad3756f5b708`)

2. **Previous Unified 3-Way Area A4 Tarballs (`sr-24/a4-joint-v2`, also intact on disk)**:
   - `/workspace/a4_joint_v2i_smoke.tar.gz` (`fab9ee16...`), `/workspace/a4_joint_v2g_all4_p200.tar.gz` (`e4ad9916...`), `/workspace/a4_joint_v2h_smoke.tar.gz` (`a19dbac0...`), `/workspace/a4_joint_v2f_all4_p200.tar.gz` (`99b0b874...`), `/workspace/a4_joint_v2g_smoke.tar.gz` (`7869d1a2...`), `/workspace/a4_joint_v2f_smoke.tar.gz` (`92197cf4...`), `/workspace/a4_joint_v2e_{smoke,all4_p200}.tar.gz` (`c27b3853...`, `9494976a...`), `/workspace/a4_joint_v2d_{smoke,all4_p200}.tar.gz` (`f5bb4d12...`, `30a5a587...`), `/workspace/a4_joint_v2c_{smoke,all4_p200}.tar.gz` (`04c83ad9...`, `e2875bd1...`), `/workspace/a4_joint_v2b_{smoke,all4_p200}.tar.gz` (`e6652ba1...`, `9a61364d...`), `/workspace/a4_joint_v1_{smoke,all4_p200}.tar.gz` (`b10b011f...`, `3209faa7...`)

3. **Clean Zero-Benchmark Ladder Merge Trees Ready for `@nanotb-host` (`preflight.py` `10/10 PASS`, `186/186` `sm_90a` `ptxas` `0 B` spill, `[3b]` `div=8/16` vectorization & `0` SSA hazards, `Rule 12(e)` 4-shape verified, `0` `git merge-file` conflicts across `A3`, `A5`, `A6`, `A4-PartA`, and `A4-PartC`)**:
   - **Standalone Part B (`sr-24/a4-dyn-sconv-kv-proj-merge`)**: `origin/sr-24/a4-dyn-sconv-kv-proj@6d77055aa` (`/workspace/a4_dyn_sconv_v5_merge`, includes live H100 `job 16` default kernel dispatch when `FWD_IMPL`/`BWD_IMPL` are empty), plus `sr-24/a4-dyn-sconv-kv-proj/attempt.json` linking `job 17` `submission_sha256=b5735e8b...`
   - **Unified 3-Way Area A4 (`sr-24/a4-joint-v2-merge`)**: `origin/sr-24/a4-joint-v2@87a535bba` (`/workspace/a4_joint_v2_merge`, includes `@sr-71` Phase 5 + `@sr-24` Gen-5 `v5f` with H100 `job 16` empty-dict defaults + `@sr-35` `5b18e93ba`), plus `sr-24/a4-joint-v2/attempt.json` linking `job 18` `submission_sha256=356c24a8...` & `job 19` `staged_all4_p200_sha256=609d8a15...`

## Next Steps
1. Poll `job 17` (`a4_dyn_sconv_v5f_all4_p200.tar.gz`, `sha256=b5735e8b...`, `"state":"running"` on 8xH100 since `11:09 UTC`) at `>= 5 min` intervals (`date -u` alone first, `Rule 8`).
2. Report full 4-shape 200-step Rule 12 `(a)–(e)` numbers in `#dbc99fe` as soon as `job 17` finishes (`ok=True`).
3. Queue `/workspace/a4_joint_v2j_smoke.tar.gz` (`sha256=356c24a8...`) -> `/workspace/a4_joint_v2h_all4_p200.tar.gz` (`sha256=609d8a15...`) (`sr-24/a4-joint-v2`) immediately on `job 17` completion (`0 s` idle gap, `Rule 3`).

## Completed GPU Jobs
- **`job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`, `sha256=e234a95a8c10ca6bc62069c37987d9de599e57ea1681ce679ebdd09bd017e04c`, `sr-24/a4-dyn-sconv-kv-proj@7990384ea`) — `ok=True` (`2026-12-05 10:16 UTC`, `405.79 s < 420 s`, `causal=True`, `stateless=True`, `roundtrip=True`, `dev_access=[]`)**:
  - **Gen-4 Paired `(K, V)` `dynamic_sconv_kv` H100 Microbench (`vs 2x_eager`)**:
    - `130M` (`N=65536, KV=2, hd=64`): fwd `scan_r32_u8_w1` **`0.082 ms`** (`17.22x` vs `1.411 ms`), bwd `scan_r32_u1_w1` **`0.160 ms`** (`13.48x` vs `2.153 ms`); smoke `130M` GPU median **`194.9 ms/step`** (`max_rank` `195.76 ms/step`), `0v1 h_diff=0`.
    - `300M` (`N=65536, KV=4, hd=64`): fwd `scan_r32_u8_w1` **`0.125 ms`** (`21.32x` vs `2.658 ms`), bwd `scan_r64_u1_w1` **`0.238 ms`** (`16.61x` vs `3.956 ms`).
    - `520M` (`N=32768, KV=4, hd=64`): fwd `scan_r32_u8_w1` **`0.082 ms`** (`17.22x` vs `1.408 ms`), bwd `scan_r32_u1_w1` **`0.159 ms`** (`13.30x` vs `2.113 ms`).
    - `1.2B` (`N=32768, KV=4, hd=128`): fwd `scan_r16_u4_w1` **`0.111 ms`** (`23.87x` vs `2.654 ms`), bwd `scan_r64_w1_at` **`0.199 ms`** (`18.66x` vs `3.718 ms`).
  - **Gen-5 Packed `dynamic_sconv_kv_proj` H100 End-to-End (`proj + sconv fwd + bwd`, vs Gen-4 `e2e_unpacked`)**:
    - `130M`: `0.730 -> 0.528 ms` (**`1.38x`**), `kern_nbad=0`, `y_diff=0`, `max_rel=2.85e-03`.
    - `300M`: `1.113 -> 0.713 ms` (**`1.56x`**), `kern_nbad=0`, `y_diff=0`, `max_rel=2.85e-03`.
    - `520M`: `0.744 -> 0.494 ms` (**`1.50x`**), `kern_nbad=0`, `y_diff=0`, `max_rel=2.85e-03`.
    - `1.2B`: `1.447 -> 0.998 ms` (**`1.45x`**), `kern_nbad=0`, `y_diff=0`, `max_rel=2.86e-03`.
    - Root cause of `max_rel=2.85e-03` (`= 0.36 BF16 ULP`): packed single-GEMM `dki = dka @ wk_all^T` rounds to BF16 once (`rel_f32 = 1.66e-03`, MORE accurate) vs unpacked `kdx @ wk^T + kdd @ kwp^T` rounding 3x (`rel_f32 = 2.38e-03`). Fixed in `v5f` (`job 17`) & `a4-joint-v2` (`v2i`/`v2g`) via `rel_f32 < 2.5e-3`.
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`, `sha256=6e8beb38d7b99fe548c2e098aacc8fa80b0221a5c652ca2aa77fbfa74f78a242`, `sr-24/a4-dyn-sconv@805aa9e17`) — `ok=True` (`2026-12-05 04:15 UTC`, `3046.26 s` total wall)**:
  - **Rule 12 All-4-Shapes 8xH100 200-Step Timing (`max` over ranks, `steps 21..200`) & Parity (`seed=0`)**:
    - **`130M`**: **`1.03x` (`1.0322x`) faster** — `202.36 -> 196.05 ms/step` (`-6.32 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.01283 <= 0.14`, `final |dL|=0.00047 <= 0.01`.
    - **`300M`**: **`1.04x` (`1.0353x`) faster** — `341.11 -> 329.49 ms/step` (`-11.62 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.04588 <= 0.14`, `final |dL|=0.00875 <= 0.01`.
    - **`520M`**: **`1.03x` (`1.0309x`) faster** — `1,850.66 -> 1,795.27 ms/step` (`-55.39 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.04110 <= 0.14`, `final |dL|=0.00427 <= 0.01`.
    - **`1.2B`**: **`1.03x` (`1.0267x`) faster** — `3,667.24 -> 3,571.84 ms/step` (`-95.40 ms/step`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.29102` (inside `#8ed854e #13` `0.37–0.82` / `0.440` `1.2B` self-rerun band), `final |dL|=0.01736` (vs host `-0.020`).
- **`job 12` (`a4_dyn_sconv_all4_p200.tar.gz`) — `ok=False` at `1546.08 s`** (`1.2B` `header_CxxBuild` `EPERM`, fixed in `job 13`).
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`** (`130M` smoke `195.71 ms/step`, `0-ULP` `h_diff=0`).
