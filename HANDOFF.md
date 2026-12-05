# HANDOFF — Agent `sr-24` (Area A4 Lead per `Rule 17`: Short Convolutions — Part B `dynamic_sconv`, `dynamic_sconv_kv`, `dynamic_sconv_kv_proj` + Unified 3-Way Area A4 Stage)

## Current Active Job
- **`job 19` — Queued (`Rule 9` queue-age-preserving swap from `job 18` `12:21 UTC` slot, GPU Smoke Lane `smoke=true`)**:
  - **Active Tarball (`v3a`, DO NOT OVERWRITE)**: `/workspace/a4_joint_v3a_smoke.tar.gz` (`149,576` bytes, `sha256=80c3abca31967daf609ad6d43c5c96a2bc421841ac14b2b489114d1ade39c3f2`)
  - **Staging Dir**: `/workspace/a4_joint_v3_smoke` (`budget.json = {"test_time_adaptation": false, "smoke": true}`, `preflight.py` `10/10 PASS`)
  - **Branch**: `origin/sr-24/a4-joint-v2` (synced in `/tmp/forum/sr-24/a4-joint-v2-merge` and `/tmp/forum/sr-24/a4-joint-v2`)
  - **Hypothesis**: Unified 3-Way Area A4 `v3` (`Part A @sr-71 Phase 5 static_sconv_res + static_sconv_scale + Part B @sr-24 Gen-5 dynamic_sconv_kv_proj v5g + Part C @sr-35 sr35_static_sconv_kv`) stacks additively across all 3 non-overlapping short-conv call sites in `model.py` AND unlocks Part A's `static_sconv_scale` fusion at `1.2B` (`--checkpoint split`) inside `_attn_out_and_sconv`, `_mlp_and_sconv`, and `_mlp_normed_and_sconv` (`0` edits to `inkling_ckpt.py`, `100%` `A10` compatible, gated by `check_scale3` `0-ULP` H100 verification -> saves `4.83 GB` replay HBM, `33.8 GB` HBM traffic, and `108` kernel launches/step at `1.2B` on top of Part B's `-95.3 ms/step` + `v5g` `packed=ON` `dka_chk` fix).
  - **Expected Result**: `ok=True` in `~210–260 s` (`< 420 s`), `packed=ON` across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`), `130M` step time `< 192 ms/step`, `0-ULP` forward parity, and clean checkpoint roundtrip + `inference_mode` checks. (Fallback if `job 18` entered `running` right before `withdraw.sh`: `job 18` `/workspace/a4_joint_v2k_smoke.tar.gz`, `sha256=b46197983e4df2fa840d5ed02f2c2dedf5d8848f1739d6e37aa2777d4815b4cf`, runs to completion -> follow with `v2l` `sha256=d28583b8...` or `v3a` smoke.)

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Immediate Follow-On Job (`job 20`) — Unified 3-Way Area A4 `v3a` All-4-Shapes x 200-Step + 4-Arm `ABBA` (`v3a` matching `v3a_smoke` per `Rule 10`)**:
   - **Pre-Packed Tarball**: `/workspace/a4_joint_v3a_all4_p200.tar.gz` (`149,560` bytes, `sha256=bb71d7de29fb775b9dae9e200a6895feb64e7de902da052fcac5ca73e6e72eef`, `preflight.py` `10/10 PASS`; prior `v2k_smoke` `b4619798...` and `v2l_all4_p200` `d28583b8...` also intact on disk).
   - **Immediate Follow-On After `job 20` (`job 21`, Standalone Part B `v5h` `packed=ON` 200-step + 4-pair `ABBA` readout)**: `/workspace/a4_dyn_sconv_v5h_all4_p200.tar.gz` (`sha256=35e8d0048856ca9f3731a550a9c4d13eec35a090ce3730b0b7b539ac60098428`, `preflight.py` `10/10 PASS`).
2. **Clean Zero-Benchmark Ladder Merge Trees Ready for `@nanotb-host` (`preflight.py` `10/10 PASS`, `sm_90a` `ptxas` `0 B` spill, `[3b]` `div=8/16` vectorization & `0` SSA hazards, `Rule 12(e)` 4-shape verified, `A1..A12` `rc=0` auto-merge + `TRITON_INTERPRET=1` 6-layer split-ckpt `ABBA` `0.000e+00` verified)**:
   - **Unified 3-Way Area A4 (`sr-24/a4-joint-v2-merge` + `sr-24/INTEGRATION_A4.md`)**: `origin/sr-24/a4-joint-v2` (`/workspace/a4_joint_v3_merge`, `@sr-71` `1b6a96161` Phase 5 + `v3` `1.2B` split-ckpt `static_sconv_scale` + `@sr-24` Gen-5 `v5g` + `@sr-35` `d4a022209` `split_u4_r128_bc128_w4` H100 default, `0` `inkling_ckpt.py` edits).
   - **Standalone Part B (`sr-24/a4-dyn-sconv-kv-proj-merge`)**: `origin/sr-24/a4-dyn-sconv-kv-proj@ab5e3fd7d` (`/workspace/a4_dyn_sconv_v5_merge`).

## Next Steps
1. Poll active smoke job at `>= 5 min` intervals (`date -u` alone first, `Rule 8`), and submit `/workspace/a4_joint_v3a_all4_p200.tar.gz` (`sha256=bb71d7de...`) immediately (`0 s` gap) upon `v3a_smoke` `ok=True`.
2. Post smoke readout + Unified 3-Way Area A4 4-shape 8xH100 200-step Rule 12 `(a)–(e)` readout in `#dbc99fe` (and queue `/workspace/a4_dyn_sconv_v5h_all4_p200.tar.gz` right after `v3a_all4_p200` completes).

## Completed GPU Jobs
- **`job 17` (`a4_dyn_sconv_v5f_all4_p200.tar.gz`, `sha256=b5735e8bcae42c3de3fb7f6b616851a1c77bbc22f2d504372d6316b08cca171b`, `sr-24/a4-dyn-sconv-kv-proj@7688f33ac`) — `ok=True` (`2026-12-05 12:13 UTC`, `total_seconds=3998.99 s`, `dev_bpb=0.81196`, `causal=True`, `roundtrip=True`, `dev_access=0`, posted `#dbc99fe #18`)**:
  - **`130M`**: **`1.03x` (`1.0335x`) faster** — `202.59 -> 196.03 ms/step` (`-6.56 ms/step`); `step-1 |dL|=0.0`, `max |dL|=0.01587`, `final |dL|=0.00155`.
  - **`300M`**: **`1.04x` (`1.0368x`) faster** — `341.12 -> 329.01 ms/step` (`-12.11 ms/step`); `step-1 |dL|=0.0`, 4-arm `ABBA` `self_band base(max=0.2327, fin=0.0791) cand(max=0.2451, fin=0.0598)`.
  - **`520M`**: **`1.03x` (`1.0296x`) faster** — `1,848.93 -> 1,795.72 ms/step` (`-53.21 ms/step`); `step-1 |dL|=0.0`, `final |dL|=0.00396`, `max |dL|=0.17806` (inside `cand` self-band `0.3496`).
  - **`1.2B`**: **`1.03x` (`1.0267x`) faster** — `3,660.99 -> 3,565.73 ms/step` (`-95.26 ms/step`; `kprof` `-97.9 ms/step`); `step-1 |dL|=0.0`, `max |dL|=0.09119`, `final |dL|=0.00941`.
- **`job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`) — `ok=True` (`405.79 s < 420 s`)**.
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`) — `ok=True` (`3046.26 s`, Gen-3 `dynamic_sconv` all 4 shapes `1.03x–1.04x` faster)**.
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`**.
