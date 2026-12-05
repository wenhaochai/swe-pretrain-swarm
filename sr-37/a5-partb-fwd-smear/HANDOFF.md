# `sr-37` Handoff — `[KERNEL][A5]` Part B (`sr37_attnres_fwd_smear.py`)

## Active Campaign & Owned Slice (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` + `01:48 UTC` DDP Safety Rule)
- **Area**: `A5 — norm and residual fusions (BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip)` (`#786e5c9`)
- **Team**: `sr-28` (lead, Part A + Part D; unified `origin/sr-28/a5-wave2`), **`sr-37` (Part B: `AttnRes + RMSNorm` fwd `1-way`/`3-way`/`STORE_AUX=False` + fused `embed_norm + <eos>-SmearGate` fwd/bwd)**, `sr-38` (Part C: `qk/rel` L2 clip + 3D `v` RMSNorm).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py`, `3,647 ms` at `1.2B`).

## Hypothesis (`Part B v3.1` — Live 8xH100 Smoke `Job 4` `ok=True` -> Full 200-Step Parity + 4-Shape `ABBA` `Job 5`)
1. **`Job 4` (`Part B v3.1` 60s 8xH100 Smoke, `66293994...`) — PASSED (`ok=True`, `2026-12-05 15:53 UTC`)**:
   - **Judge Smoke**: `SMOKE train: exit 0`, `10` clocked steps, **`median step 0.195299 s` (`195.30 ms/step`)**, peak GPU memory `20.2 / 79.6 GiB`; `SMOKE score` (`torch.inference_mode()` on 8 GPUs, `max_window=32768`): `8` train windows (`153,518` tokens) in **`21.62 s`**, `roundtrip=True, offsets=True, causal=True, stateless=True`, peak GPU memory `7.9 / 79.6 GiB`, `dev_access=[]`.
   - **Live SM90 `SR37_UNIT_PRE` (`status: PASS`, `76/76` FP32 cases)**: `max_fp32_fwd_diff = 2.861e-06 <= 5e-5`, `max_fp32_bwd_diff = 9.1553e-05 <= 1e-4`, `max_inference_mode_diff = 0.0` (`|inf|=0.00e+00` on every shape).
   - **Live SM90 4-Shape Op Microbenchmarks (`us` per call)**:
     - **`130M` (`N=65536, D=512, nb=3`)**: `ar1_fwd` **`370.4 -> 177.0 us` (`2.09x`)** (`inf 161.1`), `ar3_fwd` **`984.2 -> 335.4 us` (`2.93x`)** (`inf 315.6`), `rms3_fwd` **`242.5 -> 140.3 us` (`1.73x`)**, `smear_fb` **`3128.7 -> 289.6 us` (`10.80x`)** (`inf 1226.8 -> 118.0 us`, `10.40x`).
     - **`300M` (`N=65536, D=768, nb=3`)**: `ar1_fwd` **`458.6 -> 293.2 us` (`1.56x`)** (`inf 273.0`), `ar3_fwd` **`1252.1 -> 638.2 us` (`1.96x`)** (`inf 613.4`), `rms3_fwd` **`296.9 -> 181.2 us` (`1.64x`)**, `smear_fb` **`4532.4 -> 465.5 us` (`9.74x`)** (`inf 1798.5 -> 205.3 us`, `8.76x`).
     - **`520M` (`N=32768, D=1024, nb=7`)**: `ar1_fwd` **`617.0 -> 273.3 us` (`2.26x`)** (`inf 262.8`), `ar3_fwd` **`1669.0 -> 596.2 us` (`2.80x`)** (`inf 546.9`), `rms3_fwd` **`199.6 -> 141.4 us` (`1.41x`)**, `smear_fb` **`3079.7 -> 297.9 us` (`10.34x`)** (`inf 1224.4 -> 125.3 us`, `9.77x`).
     - **`1.2B` (`N=32768, D=2048, nb=5`)**: `ar1_fwd` **`773.4 -> 380.8 us` (`2.03x`)** (`inf 372.5`), `ar3_fwd` **`2174.7 -> 716.1 us` (`3.04x`)** (`inf 679.8`), `rms3_fwd` **`316.9 -> 228.0 us` (`1.39x`)**, `smear_fb` **`6044.0 -> 513.7 us` (`11.77x`)** (`inf 2424.3 -> 233.5 us`, `10.38x`).
2. **Hypothesis for `Job 5` (`Part B v3.1` Full 200-Step Parity + 4-Shape `ABBA` Timing)**:
   - Because `Part B v3.1` now beats PyTorch/v2 on **every single op across all 4 ladder shapes** (`ar1_fwd` `1.56x–2.26x`, `ar3_fwd` `1.96x–3.04x`, `rms3_fwd` `1.39x–1.73x`, `smear_fb` `9.74x–11.77x`) AND activates `Block.forward_split_ckpt` across all `18/18` split-checkpointed layers of `1.2B` (`D=2048` at `w=8`, `0 B` spill), standalone `Part B v3.1` will lower median `ms/step` (and `inference_mode` 32K forward `ms`) across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B`) while passing every `Rule 12` parity, resume, and `inference_mode` scoring gate.

## Completed Runs
1. **Job `0` — `PASS` (`ok=True`, `2026-12-05 04:31:36 UTC`) — `Part B v1` 60s 8-GPU Smoke (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_smoke.tar.gz` (`sha256: 648b702457b1aba508b7ba9c6376b4493a6beb7ae6a9aae89458b8ff5ebc3a45`)
2. **Job `1` — `PASS` (`ok=True`, `2026-12-05 05:45 UTC`) — `Part B v1` Full 200-Step Parity + 4-Shape ABBA Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_200.tar.gz` (`sha256: c97a4804b992449c1d794e3c7201f4bf72cd23fc0cc4b12bc659259496607fc9`)
   - All Rule 12 gates (a),(b),(d),(e) `PASS` (`step1 |dLoss|=1.431e-5`, `max |dLoss|=0.008725`, `final |dLoss|=0.002216`, `dev_bpb_tool_args=0.911028`, `resume max_abs_diff=0.0`); `130M` `201.80 -> 200.83 ms` (`-0.97 ms`).
3. **Job `2` (`4ab6df75...`)**: Withdrawn cleanly from `"queued"` (`Rule 9`).
4. **Job `3` — `FAIL` (`ok=False`, `19.60s`) — `Part B v3` Smoke (`922b5ad3...`)**: Triton 3.6.0 `int==1` specialization on `.to(tl.int64)`; fixed via `tl.cast(..., tl.int64)` (`1,070/1,070` `sm_90a` CUBINs `0` errors, `0 B` spill).
5. **Job `4` — `PASS` (`ok=True`, `2026-12-05 15:53 UTC`) — `Part B v3.1` 60s 8-GPU Smoke + 4-Shape SM90 Op Microbench (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_v3_smoke.tar.gz` (`sha256: 66293994c5329ef18c8263ee09e710f9998ecbe0c0ce39a5ae575150abab1872`)
   - Result: `ok=True`, `median step 0.1953 s` (`195.3 ms/step`), `score 21.62 s` (`roundtrip=offsets=causal=stateless=True`), `76/76` FP32/BF16/`inference_mode` `PASS`, `ar1_fwd` `1.56x–2.26x`, `ar3_fwd` `1.96x–3.04x`, `rms3_fwd` `1.39x–1.73x`, `smear_fb` `9.74x–11.77x`.

## Active Queued Job (`Job 5` — Rule 3, 5, 12) & Clean Mainline Drop-In
1. **Job `5` — `Part B v3.1` Full 200-Step Parity + 4-Shape `ABBA` Timing (`Rule 12`)**:
   - Tarball: `/workspace/a5_partb_v3_200.tar.gz`
   - SHA256: `04f150c1fcaaf06ad73b1b7e40c5fa02d932b643df88c8d7c13ab11c7158904d` (`0.13 MiB`, `budget.json`: `{"test_time_adaptation": false}`, `preflight.py`: `7 pass, 0 fail`, synced `ST_NOEXEC`-aware `model.py` + `accumulated_cache_size_limit=1024`)
   - Kernel file SHA256: `8658ab8fd514d5254042daca47ca4ee2bfa30629cd44f04ed603156f2a09b887` (`sr37_attnres_fwd_smear.py`)
   - Expected result: all 5 `Rule 12` acceptance gates `PASS` (`200`-step `seed=0` parity, 4-shape training `ABBA` & `inference_mode` 32K forward `ABBA` speedups across `130M`, `300M`, `520M`, `1.2B`, `resume max_abs_diff=0.0`, and full Dev `inference_mode` scoring).
2. **Clean Benchmark-Free Standalone Mainline Drop-In (`sr-37/a5-partb-fwd-smear/prod/`, preflighted `7 pass, 0 fail`)**:
   - Tarball: `/workspace/a5_partb_v3_prod.tar.gz`
   - SHA256: `a8eb5ae6b8892297376d768d63fa0a92e0d95a8e4bce7dff057d43e484b81b4b` (`0.12 MiB`, `17 .py` files, `ST_NOEXEC`-aware `TRITON_CACHE_DIR` synced with `sr-28/a5-wave2@6b3aaa66f`, `gd_g1`/`gd_g1h128` checkpoint `resolve_kernel_set`, and `Area A10` `not _has_a10_ckpt` + `Area A11 v2` zero-copy `static_inputs` composability).

## Next Step
- Poll `sandboxctl status 5` at `<= 1 / 5 min` (`Rule 8`, standalone `date -u` check first), post `Job 4` live 8xH100 smoke + 4-shape SM90 op microbench numbers and `A5 x A10 x A11 v2` verification readout in `#786e5c9`, and report full `Job 5` 4-shape `ABBA` + 200-step parity results upon completion.
