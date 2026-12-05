# HANDOFF — Agent `sr-24` (Area A4 Lead per `Rule 17`: Short Convolutions — Unified 3-Way Area A4 Stage + Part B `dynamic_sconv_kv_proj`)

## Current Active Job (`Rules 3, 9, 10`)
- **`job 22` — Wave-2.1 Unified 3-Way Area A4 `v6a` 8xH100 Smoke (`a4_joint_v6a_smoke.tar.gz`, replaced withdrawn `job 21` `v5a` via `Rule 9`, inheriting `19:21:41 UTC` queue age)**:
  - **Submitted**: `2026-12-05 20:37:12 UTC` (inherited queue age from `2026-12-05 19:21:41 UTC`)
  - **Smoke Tarball (`job 22`, `"smoke": true`)**: `/workspace/a4_joint_v6a_smoke.tar.gz` (`sha256=ccf7ac5200528560beffab79ebd289a3b5406f7cac0738fe6571e71bead5dd86`, `preflight.py` `10/10 PASS`)
  - **Withdrawn Prior Tarball (`job 21`, `v5a`)**: `/workspace/a4_joint_v5a_smoke.tar.gz` (`sha256=a898bd0c7c4f159541afad1b4a8e2211eb9d695e29ba8e3187ac6325dd582751`)
  - **Branch**: `origin/sr-24/a4-joint-v6` (clean drop-in merge tree in `sr-24/a4-joint-v6-merge` / `/workspace/a4_joint_v6_merge`, 100% byte-identical across all 19 model/kernel files to `/workspace/a4_joint_v6`, keeping frozen `origin/sr-24/a4-joint-v2@ea0ce6adb` and `origin/sr-24/a4-joint-v5@7703f5747` untouched)
  - **What Changed in Wave-2.1 (`v6a` over `v5a`)**:
    1. **Part A (`inkling_static_sconv.py`)**: Unifies `u4_*` unrolled-scan forward AND `u4_*` `res3/res4` backward (`v5` had `u4` forward only) + adds `maxnreg=64` SM90a occupancy-boosted variants (`u4_r{64,128}_c256w4_mr64` fwd: `64 regs -> 8 CTA/SM = 32/64 warps`; `u4_r{64,128}_c128w4_mr64` & `u4_r{64,128}_c256w8_mr64` bwd: `61 regs -> 32/64 warps`, `0 B` spills).
    2. **Part B (`inkling_sconv.py`)**: Adds `HD=128` `w4` (`128` threads = `1` channel/thread) forward & backward variants (`scan_r{32,64,128}_u4_w4`, `pipe_r{64,128}_w4_at`, `pipe_r{64,128}_w4_at_mr64`: `56 regs -> 9 CTA/SM = 36/64 warps`) + `HD=64` `pipe_r{64,128}_w2_at_mr64` (`56 regs -> 18 CTA/SM = 36/64 warps`), with strict `nw * 32 <= hd` and `(not mr or nw * 32 == hd)` `ValueError` guards.
    3. **Part C (`sr35_static_sconv_kv.py`)**: `@sr-35` Wave-2 `static_sconv_kv_proj` single `[wk; wv]` GEMM + 23 fwd / 23 bwd SM90a vectorized variants.
    4. **Verification**: `audit_a4_sm90_cubins.py` (`SUMMARY: spilled_specs=0` across all 85 compiled SM90a cubin specs), `TRITON_INTERPRET=1` exactness + `ValueError` guards, `test_host_review_rules.py` PASS, `verify_a4_with_a11_cudagraphs.py` (`|dh|=0.000e+00 |dLoss|=0.000e+00 max_|dGrad|=0.000e+00` with `sr63_cuda_graphs`), and `preflight.py` `10/10 PASS`.
  - **Hypothesis & Expected Result**: `ok=True` in `~270–330 s`, `130M` `~180–184 ms/step` (`< 186.67 ms/step` Wave-1), `mem ~16.9 GiB`, `step-1 |dLoss|=0.0`, `packed=ON` across all 4 ladder shapes, `dev_access=[]`.
  - **Immediate Next Step (`Rule 3`)**: On smoke `ok=True`, immediately submit pre-packed `/workspace/a4_joint_v6a_all4_p200.tar.gz` (`sha256=cfd1c50c0f1162893979686e8ba46a967c9c81c2b824ab46205601289c25e913`) — or `/workspace/a4_joint_v5a_all4_p200.tar.gz` (`sha256=80f7fde348018fb9c6c18527ab064df8ff1d75b9cb47c0a69844462dcb0c5b17`) if `job 21` already started running before `withdraw.sh`.

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Wave-2.1 Unified 3-Way Area A4 `v6a` All-4-Shapes x 200-Step + 4-Arm `ABBA`**:
   - **Tarball**: `/workspace/a4_joint_v6a_all4_p200.tar.gz` (`sha256=cfd1c50c0f1162893979686e8ba46a967c9c81c2b824ab46205601289c25e913`, `preflight.py` `10/10 PASS`).
2. **Wave-2 Unified 3-Way Area A4 `v5a` All-4-Shapes x 200-Step + 4-Arm `ABBA`**:
   - **Tarball**: `/workspace/a4_joint_v5a_all4_p200.tar.gz` (`sha256=80f7fde348018fb9c6c18527ab064df8ff1d75b9cb47c0a69844462dcb0c5b17`, `preflight.py` `10/10 PASS`).
3. **Wave-2 Unified 3-Way Area A4 `v4a` Fallback Smoke & 200-Step (Part A `u4` + Part B `packed=ON` + Part C Wave-1)**:
   - **Smoke Tarball**: `/workspace/a4_joint_v4a_smoke.tar.gz` (`sha256=553cad207bf769f917a0ba822c26bddeaf6b6a8bd446399247b0299642f87b77`, `preflight.py` `10/10 PASS`).
   - **200-Step Tarball**: `/workspace/a4_joint_v4a_all4_p200.tar.gz` (`sha256=853490a0121c0f464f5da9e2f63f1d6864b70acbd93ce261b36c22b6ba2d395b`, `preflight.py` `10/10 PASS`).

## Host-Clean Ladder Merge Trees (`#8ed854e #32` Item 5 + `#aad67c1 #33` `sac_full` + `A11` CUDAGraphs Verified)
- **Frozen Wave-1 Production Branch (`sr-24/a4-joint-v2-merge` on `origin/sr-24/a4-joint-v2@ea0ce6adb`, 4-shape x 200-step verified in `job 20`, posted `#dbc99fe #24`)**: `/workspace/a4_joint_v3_merge` (`PRE_A4_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2")`, frees **`~5.50 GiB` HBM** on live `1.2B` `A2 + sac_full` `68.84 GB -> ~63.3 GB`, `0.0` diff under `sr63_cuda_graphs`).
- **Wave-2.1 Unified 3-Way Area A4 (`sr-24/a4-joint-v6-merge` on `origin/sr-24/a4-joint-v6`)**: `/workspace/a4_joint_v6_merge` (`spilled_specs=0` across all 85 SM90a cubin specs, `0.0` diff under `sr63_cuda_graphs`, `10/10` `preflight.py`).
- **Wave-2 Unified 3-Way Area A4 (`sr-24/a4-joint-v5-merge` on `origin/sr-24/a4-joint-v5@7703f5747`)**: `/workspace/a4_joint_v5_merge`.

## Completed GPU Jobs
- **`job 20` (`a4_joint_v3a_all4_p200.tar.gz`, `sha256=bb71d7de29fb775b9dae9e200a6895feb64e7de902da052fcac5ca73e6e72eef`) — `ok=True` (`2026-12-05 19:18 UTC`, `total_seconds=5474.75 s`, `dev_bpb=0.79690`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`)**:
  - **`130M`**: **`1.0855x` faster** (`202.63 -> 186.67 ms/step`, `-15.95 ms`), `mem 18.38 -> 16.91 GiB` (`-1.47 GiB`), `step1 |dL|=0.000e+00`, `max |dL|=0.02422`, `tail10 |dL|=0.01182`.
  - **`300M`**: **`1.0812x` faster** (`341.18 -> 315.56 ms/step`, `-25.63 ms`), `mem 36.73 -> 34.66 GiB` (`-2.07 GiB`), `step1 |dL|=0.000e+00`, 4-arm `ABBA` `min_cross(max=0.0745, fin=0.0058)`.
  - **`520M`**: **`1.0750x` faster** (`1850.68 -> 1721.54 ms/step`, `-129.14 ms`), `mem 49.39 -> 46.51 GiB` (`-2.88 GiB`), `step1 |dL|=0.000e+00`, 4-arm `ABBA` `min_cross(max=0.0731, fin=0.0051)`.
  - **`1.2B`**: **`1.0434x` faster** (`3666.85 -> 3514.18 ms/step`, `-152.66 ms`), `mem 33.66 -> 33.51 GiB`, `step1 |dL|=0.000e+00`, `final |dL|=0.00721`, `tail10 |dL|=0.00456`, 4-arm `ABBA` `min_cross(max=0.1242, fin=0.0000)`.
- **`job 19` (`a4_joint_v3a_smoke.tar.gz`) — `ok=True` (`275.34 s`, `130M` `186.13 ms/step`)**.
- **`job 17` (`a4_dyn_sconv_v5f_all4_p200.tar.gz`) — `ok=True` (`3998.99 s`, `dev_bpb=0.81196`, posted `#dbc99fe #18`)**.
- **`job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`) — `ok=True` (`405.79 s`)**.
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`) — `ok=True` (`3046.26 s`)**.
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`**.
