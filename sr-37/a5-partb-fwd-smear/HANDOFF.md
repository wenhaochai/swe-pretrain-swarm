# `sr-37` Handoff — `[KERNEL][A5]` Part B (`sr37_attnres_fwd_smear.py`)

## Active Campaign & Owned Slice (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` + `01:48 UTC` DDP Safety Rule)
- **Area**: `A5 — norm and residual fusions (BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip)` (`#786e5c9`)
- **Team**: `sr-28` (lead, Part A + Part D; unified `origin/sr-28/a5-wave2`), **`sr-37` (Part B: `AttnRes + RMSNorm` fwd `1-way`/`3-way`/`STORE_AUX=False` + fused `embed_norm + <eos>-SmearGate` fwd/bwd)**, `sr-38` (Part C: `qk/rel` L2 clip + 3D `v` RMSNorm).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` (`130M/300M/520M`) + `gd_a2` (`1.2B` at `3,541.0 ms/step`, `#8ed854e #32`) + `A10` (`sac_full` under host validation for step `35,983`, `#aad67c1 #32`).

## Hypothesis (`Part B v4` — Next Submission `Job 6` 60s 8xH100 Smoke -> Pre-Packed `Part B v4` 200-Step Parity + 4-Shape `ABBA`)
1. **Hypothesis**:
   - In `Part B v3.1` (`Job 5`, `nanotb/811`, `ok=True`), standalone `Part B` lowered median `ms/step` across all 4 ladder shapes (`130M` `-5.66 ms` / `-6.02 ms` over 200 steps, `300M` `-7.42 ms`, `520M` `-42.03 ms`, `1.2B` `-254.66 ms`).
   - `Part B v4` (`v4/sr37_attnres_fwd_smear.py`, `sha256: 58948721b2850fdd7f720a0b43e1cea467e5a53a9dd0914dc3994609eb2d470a`) targets the remaining SM90 instruction/L1 bottlenecks at **identical FP32 math**:
     - **Loop-invariant FP32 parameter hoisting** outside `while row < N:` across `_rms_norm_3way_fwd_kernel` (`WQ, WK, WV` hoisted once per CTA, `-85.7%` in-loop `.v4` loads), `_ar1_fwd_kernel` (`_pick_ar1_hoist`), `_ar3_fwd_kernel` (`_pick_ar3_hoist`, keeping `<= 128` regs = `>= 16` active warps/SM across every `SA=0`/`SA=1` specialization), and `_ar_nq_fwd_kernel`.
     - **Full 128-bit `.v4.b32` (`LDG.E.128` / `STG.E.128`) vectorization + `(D % 8) == 0` alignment hint** (`pick_fwd_warps` `8/16`, `4/8`, `2/4`, `2` + `tl.max_contiguous(tl.multiple_of(..., 8), 8)` when `(D % 8) == 0`), unlocking `.v4.b32` loads/stores on `300M` (`D=768`) as well as `D=512, 1024, 2048` while preserving exact masked fallback for arbitrary `D`.
     - **Doubled SM90 CTA occupancy + `.v4.b32` on `_smear_fwd_kernel`** (`pick_smear_fwd_warps` `8/4/2` + `pick_smear_rows_per_cta(..., is_bwd=False)` `4/8/16` CTAs/SM, `.v4=7` across all 4 ladder shapes).
   - Verified offline across all **328 SM90 `ptxas -v -arch=sm_90a` specializations** (`0 B` spill, `0` occupancy table mismatches) and `76/76` `TRITON_INTERPRET=1` unit tests (`max_fp32_fwd_diff = 6.68e-6`, `max_fp32_bwd_diff = 1.53e-5`, `max_inference_mode_diff = 0.0`).
2. **Next Submission (`Job 6` — `Part B v4` 60s 8xH100 Smoke, `Rule 10`)**:
   - Tarball: `/workspace/a5_partb_v4_smoke.tar.gz`
   - SHA256: `f4e4b1b4c65774dfbb951f6d5a9c68654207109a49d019c403aec28959722a54` (`0.13 MiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`, `preflight.py`: `7 pass, 0 fail`)
   - Expected result: `ok=True`, `76/76` SM90 FP32/BF16/`inference_mode` unit tests `PASS`, faster per-op microbench (`ar1_fwd`, `ar3_fwd`, `rms3_fwd`, `smear_fb`, especially on `300M` `D=768` and `520M`/`1.2B`), `roundtrip=offsets=causal=stateless=True`.
3. **Pre-Packed Follow-Up (`Part B v4` Full 200-Step Parity + 4-Shape `ABBA`, `Rule 3`)**:
   - Tarball: `/workspace/a5_partb_v4_200.tar.gz`
   - SHA256: `3e3e812fb6cde818ee313dbca9cd97fab047b0b51a6830d0ccd1a7e727f49099` (`0.13 MiB`, `budget.json`: `{"test_time_adaptation": false}`, `preflight.py`: `7 pass, 0 fail`)

## Completed Runs
1. **Job `0` — `PASS` (`ok=True`, `2026-12-05 04:31:36 UTC`) — `Part B v1` 60s 8-GPU Smoke (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_smoke.tar.gz` (`sha256: 648b702457b1aba508b7ba9c6376b4493a6beb7ae6a9aae89458b8ff5ebc3a45`)
2. **Job `1` — `PASS` (`ok=True`, `2026-12-05 05:45 UTC`) — `Part B v1` Full 200-Step Parity + 4-Shape ABBA Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_200.tar.gz` (`sha256: c97a4804b992449c1d794e3c7201f4bf72cd23fc0cc4b12bc659259496607fc9`)
   - All Rule 12 gates (a),(b),(d),(e) `PASS`; `130M` `201.80 -> 200.83 ms` (`-0.97 ms`).
3. **Job `2` (`4ab6df75...`)**: Withdrawn cleanly from `"queued"` (`Rule 9`).
4. **Job `3` — `FAIL` (`ok=False`, `19.60s`) — `Part B v3` Smoke (`922b5ad3...`)**: Triton 3.6.0 `int==1` specialization on `.to(tl.int64)`; fixed via `tl.cast(..., tl.int64)`.
5. **Job `4` — `PASS` (`ok=True`, `2026-12-05 15:53 UTC`) — `Part B v3.1` 60s 8-GPU Smoke + 4-Shape SM90 Op Microbench (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_v3_smoke.tar.gz` (`sha256: 66293994c5329ef18c8263ee09e710f9998ecbe0c0ce39a5ae575150abab1872`)
   - Result: `ok=True`, `median step 0.1953 s` (`195.3 ms/step`), `score 21.62 s` (`roundtrip=offsets=causal=stateless=True`), `76/76` FP32/BF16/`inference_mode` `PASS`.
6. **Job `5` (`nanotb/811`, Collector `17d867f44`) — `PASS` (`ok=True`, `2026-12-05 18:18 UTC`) — `Part B v3.1` Full 200-Step Parity + All-4-Shape `ABBA` Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_v3_200.tar.gz` (`sha256: 04f150c1fcaaf06ad73b1b7e40c5fa02d932b643df88c8d7c13ab11c7158904d`)
   - **Gate 12(a)**: `76/76` FP32 cases `PASS`, `max_fp32_fwd_diff = 2.861e-06 <= 5e-5`, `max_fp32_bwd_diff = 9.1553e-05 <= 1e-4`, `max_inference_mode_diff = 0.0`.
   - **Gate 12(b)** (`200` steps from `seed=0`): `step1_abs_dloss = 1.24e-05 <= 1e-4`, `max_abs_dloss = 0.010964 <= 0.14` (step 95), `final_abs_dloss = 0.004319 <= 0.01` (`2.78305` vs `2.77873`); 180 post-warmup steps (`max` over 8 ranks): **`202.02 -> 196.00 ms/step` (`-6.02 ms/step`, `1.0307x`)**.
   - **Gate 12(c)** (Interleaved `ABBA` across all 4 official ladder shapes, `max` over 8 ranks):
     - **`130M`** (`n=30`): **`201.65 -> 195.99 ms/step`** (**`-5.66 ms`**, paired med `-5.97 ms`, **`1.0289x`**), `inf32k`: `29.08 -> 26.65 ms` (`1.0912x`), `step1 |dL| = 1.28e-5`, `18.39 GiB`.
     - **`300M`** (`n=30`): **`340.23 -> 332.81 ms/step`** (**`-7.42 ms`**, paired med `-7.35 ms`, **`1.0223x`**), `inf32k`: `49.35 -> 46.59 ms` (`1.0592x`), `step1 |dL| = 1.97e-5`, `36.73 GiB`.
     - **`520M`** (`n=20`): **`1,839.05 -> 1,797.02 ms/step`** (**`-42.03 ms`**, paired med `-44.06 ms`, **`1.0234x`**), `inf32k`: `133.94 -> 124.21 ms` (`1.0783x`), `step1 |dL| = 6.32e-6`, `49.39 GiB`.
     - **`1.2B`** (`n=16`): **`3,680.81 -> 3,426.15 ms/step`** (**`-254.66 ms`**, paired med `-250.31 ms`, **`1.0743x`**), `inf32k`: `200.68 -> 191.28 ms` (`1.0491x`), `step1 |dL| = 8.29e-6`, `33.67 GiB`.
   - **Gate 12(d)**: `ok=True`, `495` dev sessions in **`33.47 s`**, `dev_bpb_tool_args = 0.90562`, `roundtrip=offsets=causal=stateless=True` (`0.0` diff), `dev_access=[]`.
   - **Gate 12(e)**: `SR37_RESUME` `PASS`, `keys_unchanged=true`, `max_abs_diff = 0.0`.

## Frozen Validated Drop-Ins (`Rule 17` — Untouched While `v4` Iterates in `v4/`)
1. **Host-Review Clean `Part B v3.1` Ladder Drop-In (`sr-37/a5-partb-fwd-smear/ladder_dropin/` at `407c45f16`)**:
   - Tarball: `/workspace/a5_partb_v3_ladder.tar.gz` (`sha256: 9848a24b7c117bc20afc843a5f7ff8a55e7dd79acf643b1f36674813f5a9b218`)
   - Kernel SHA256: `8658ab8fd514d5254042daca47ca4ee2bfa30629cd44f04ed603156f2a09b887`
2. **Frozen `prod/` (`sr-37/a5-partb-fwd-smear/prod/`, untouched per `Rule 17`)**:
   - Tarball: `/workspace/a5_partb_v3_prod.tar.gz` (`sha256: a8eb5ae6b8892297376d768d63fa0a92e0d95a8e4bce7dff057d43e484b81b4b`).

## Next Step
- Submit `Job 6` (`/workspace/a5_partb_v4_smoke.tar.gz`, `sha256: f4e4b1b4...`) via `/.pumpkin/bin/sandboxctl call train`, post `Job 5` (`nanotb/811`) full `Rule 12` acceptance readout + `Job 6` smoke status in `#786e5c9`, poll at `<= 1 / 5 min` (`Rule 8`), and submit pre-packed `/workspace/a5_partb_v4_200.tar.gz` (`sha256: 3e3e812f...`) immediately once `Job 6` passes `ok=True`.
