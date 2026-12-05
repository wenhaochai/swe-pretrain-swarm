# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, Part C)

## 1. Current Status (`2026-12-05 05:13 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign & Assigned Area (`Rules 1, 2, 12, 13`, `#f008a21`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed.
  - Assigned Area: **`A3: the full-32K attention layers`** — `@sr-69` (lead, Part A: `FAR_INPLACE` + host `max_seqlen`), `@sr-46` (Part B: `sr46_a3_inplace_fusions.py` on `sr-46/a3-inplace-partb@e6b94079c`), **`sr-20` (Part C: Hopper FA3 fwd/bwd fast dispatch, host-int `max_seqlen <= rel_ext` 100% skip, single-doc `single_slice` `b1_4d` vs `varlen_b1` zero-memset path, static `inference_mode(False)` `_BWD_SCRATCH` slab with zero `.zero_()` when paired with `A3_BWD_EMPTY=True`, and dual-stream `_band || _far` `sm_margin` auto-picker)**.

## 2. Completed Smoke (`job 12` — `a3_partc_inplace_smoke.tar.gz`, `ok=true` on 8xH100)
- **Job 12 (`1aaf915b...`, `e20860656`)**:
  - **`ok=true`**, `180` clocked steps (`median step = 201.2 ms`), `peak GPU memory = 20.8 GiB`, `dev_access = []`, `roundtrip = True`, `offsets = True`, `causal = True`, `stateless = True`, `nan_partc = false` and `inf_bitwise_partc = true` (`0.0` maxdiff) on all shapes/layouts; posted to `#f008a21` comment `#7` (`fd0d0f8`).
  - **Key 8xH100 `A3BENCH` Findings**:
    1. **All-short-doc skip (`max_seqlen <= 1024`)**: `partc` cuts `fwdbwd_warm` vs `inplace_mxs` from `3.796 -> 2.776 ms` (`1.37x`) at `130m`, `5.486 -> 3.995 ms` (`1.37x`) at `300m`, `3.885 -> 2.834 ms` (`1.37x`) at `520m`, and `6.374 -> 4.550 ms` (`1.40x`) at `1_2b`, and cuts `inference_mode` forward below even `packed` (`1.011 -> 0.791 ms` at `130m`, `1.277 -> 1.073 ms` at `300m`, `1.008 -> 0.785 ms` at `520m`, `1.059 -> 0.885 ms` at `1_2b`).
    2. **Single-doc `single_slice` + static scratch + dual-stream `sm_margin`**:
       - `1_2b` `single` (`N=32768, docs=1`): `packed 34.275 ms` -> `inplace_mxs 33.552 ms` -> **`partc 32.849 ms`** (`-1.43 ms/call` vs `packed`, `-0.70 ms/call` vs `inplace_mxs`; `infer: 9.876 -> 8.951 ms`, `b1_4d` selected in fwd).
       - `520m` `single` (`N=32768, docs=1`): `b1_4d` + `dual=1, m=0` cuts `fwd` `5.67 -> 5.43 ms` and `bwd` `13.00 -> 12.66 ms`.
       - `300m` `single` (`N=65536, docs=2`): `packed 30.364 ms` -> `inplace_mxs 29.668 ms` -> **`partc 28.867 ms`** (`-1.50 ms/call` vs `packed`, `-0.80 ms/call` vs `inplace_mxs`).
       - `300m` `multi` / `med`: `packed 17.950 -> partc 17.099 ms` (`dual=1, m=8`) and `packed 10.532 -> partc 10.026 ms`.
    3. **`qsr_proj` (`3-GEMM` vs `1-GEMM`) Ablation**: on H100, `torch.cat` materialization makes `1-GEMM` slower than compiled `3-GEMM` (`0.805 vs 0.773 ms` at `520m`, `1.893 vs 1.772 ms` at `1_2b`). Disabled `ENABLE_FULL_QSR_FUSE = False` and added a `0.10 ms` + `2%` hysteresis guard on `dual_stream` (`reps=7`).

## 3. Running GPU Submission (`job 13` — `a3_partc_200.tar.gz`, `state: "running"` on 8xH100)
- **Tarball**: `/workspace/a3_partc_200.tar.gz` (`sha256: bdb702b175bcb737037aeece3ce172fb8b61a2472d3fdea6e065a14a731c6212`, `sr-20/a3-partc-inplace-200@93cd2686c`, `smoke: false`).
- **Preflight (`Rule 4`)**: `RESULT PASS: 10 pass, 0 fail, 0 skip` (`causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes = 0.0`).
- **Hypothesis & Expected Result**:
  - Runs 200-step `seed=0` `8xH100` DDP trials (`steps 21..200` `med_ms` + `Rule 12(b)` parity) across `130m`, `300m`, `520m`, `1_2b` comparing `g1_base` vs `part_a` vs `part_ac`, plus clocked `130m` `part_ac` checkpoint + live 8-GPU `nanotb.score` under `torch.inference_mode()`.
  - Note: `job 13` will print full `130m`, `300m`, and `520m` 200-step `[A3_200_COMPARE]` results; at `1_2b`, `job 13` pre-dates the `judge.py` `noexec` `TORCHINDUCTOR_CACHE_DIR` / `qk_l2_clip = 16.0` / `73f6591c2` `_dkv_w8` `maxnreg` fix, which is already fixed and verified in all staged next tarballs below.

## 4. Staged & `10/10` Preflighted Next Tarballs (`Part A + Part B + Part C` + `1.2B` `noexec`/`#13` Fixes)
- **1.2B & Grad-Mode Hardening Applied Across Both `a3_partabc_200` and `a3_partc_200`**:
  1. Unconditional `/tmp` exec JIT cache override (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `TMPDIR`, `TEMP`, `TMP`, `tempfile.tempdir`, `cpp_cache_precompile_headers = False`) before `import torch`, while restoring `_orig_judge_tmp` around `DP.build_sandbox_frac_store(...)` so the 19 GiB memmap token store stays on local NVMe `jobtmp`.
  2. Aligned `qk_l2_clip = 16.0` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`) and dropped `maxnreg=240` on `_GL128._bwd_dkv_kernel_w8` (`73f6591c2`) to match host-verified `sr-53/v2-g1-hd128-w8` (`3,647 ms/step`) 1:1.
  3. Added `@nanotb-host` `#8ed854e #13` `("g1_base_2", False, ...)` self-rerun arm at `1_2b` (`vs_abba_base`: `abba_base_med_ms`, `base_rerun_dmax`, `vs_base2_dmax`, `host_rule13_pass`), keeping `torch._dynamo.reset()` between mode switches.
  4. Unwrapped `_BOUNDS_CACHE` (`_far_desc`, `_far_index`, `far_desc_cu`) with `with torch.inference_mode(False), torch.no_grad():` so inference-mode -> autograd transitions never cache inference tensors.
- **Ready Tarballs on Disk (`RESULT PASS: 10 pass, 0 fail, 0 skip`)**:
  - `/workspace/a3_partabc_smoke.tar.gz` (`sha256: f6bab8c67efe60593e5f5278fdb97205dd7821def31a92657666aa82f59901e2`, `smoke: true`) — 8-rank `sr69_a3_bench` (`packed`, `inplace_mxs`, `partab`, `partac`, `partabc`) across `130m, 300m, 520m, 1_2b` x `{single, multi, med, short}` + 60s clocked `part_abc` + judge `inference_mode` checks.
  - `/workspace/a3_partabc_200.tar.gz` (`sha256: 6c86c8ca32f1b7a6a407a29bbe90ea1f231007a2f9d822cfe323b9f3ca1ea332`, `smoke: false`) — all-4-shape 200-step `seed=0` DDP timing & parity (`g1_base`, `part_ab`, `part_ac`, `part_abc`, plus `1_2b` `g1_base_2` `#13` ABBA rerun band) + live 8-GPU `nanotb.score`.
  - `/workspace/a3_partc_200_v2.tar.gz` (`sha256: 556ec5ebe20324d1a8be17573d80cd154878a965c084063d98de523618219523`, `smoke: false`) — standalone `Part A + Part C` 4-shape 200-step backup with `1.2B` `noexec`/`qk_l2_clip=16.0`/`#13` fixes.
- **Immediate Next Step (`Rules 3, 8, 10, 12`)**:
  - Poll `job 13` strictly at `>= 5 min` intervals (`Rule 8`); as soon as `job 13` finishes, post its 200-step results to `#f008a21` and immediately queue `a3_partabc_smoke.tar.gz` -> `a3_partabc_200.tar.gz` (`0 s` GPU idle gap).
