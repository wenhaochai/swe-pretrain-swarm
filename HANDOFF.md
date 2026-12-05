ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step `(base, cand, cand, base)` timing/parity harness + Joint Area A2 (`dq + dkv + fwd`) integration (`#8ed854e`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, `200`-step seed-0 parity `max |dLoss| = 0.204` vs rerun, `final dLoss = -0.004`, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- `v2-130m-d-joint` smoke (job 18: **`ok=True`**, **`184.84 ms/step`** at `130M`, `-15.76 ms/step` / `1.085x` on top of `G1`, `|dLoss_1| = 5.9e-5 <= 1e-4`), plus verified single-factor smokes `G3`, `G2b`, `G4`, `G5`, `G6`, `G7`.
- Job 20 (`v2-4ladder-matrix` smoke): fixed `torch._dynamo.reset()` crash permanently via one shape per process (`--shape {130m,300m,520m,1_2b}`) and dynamic Python kernel toggling (`inkling_attn_fused.set_a2_attn_mode(...)`).
- Area A2 Part B (`@sr-70`, `s70_n4m32`): **PASSED Rule 12(b)/(c) on 8xH100** (`3,678.8 -> 3,628.2 ms/step`, `-50.7 ms/step` = `1.01x`, `0.0/0.0` vs `v3`, `step-1 |dL| = 0.0`, `final 0.0047`, `max 0.59` inside `0.37-0.82` self-rerun band; confirmed by `nanotb-host` in `#8ed854e` `#13`).
- `v4` Critical `1.2B` `judge.py` `noexec` FUSE JIT-cache & `qk_l2_clip = 16.0` fix + Wave-4 `_bwd_dq_kernel_2cta_tma_pipe` (`dq_tmap_hp{2,4}`):
  - Unconditionally overrides `judge.py`-preset `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, and `TMPDIR` onto exec-enabled `/tmp` in both `train.py` and `model.py` (while preserving NVMe `jobtmp` for `DP.build_sandbox_frac_store`) + aligns `LADDER_SHAPES["1_2b"]["qk_l2_clip"] = 16.0` with `sr-53/v2-g1-hd128-w8@5e97c0e4` + collective error broadcast on `save_submission_checkpoint` + zero `dist.*` calls in `finally:`.
  - Adds Wave-4 `_bwd_dq_kernel_2cta_tma_pipe` (`dq_tmap_hp{2,4}`): dual power-of-2 TMA descriptors `desc_pb0` (`[BM, 16]`) + `desc_pb1` (`[64, 16]`) pruning `-37.5%` `PB` TMA bytes (`104.05 KiB <= 112.50 KiB -> 2 CTAs/SM`), `0 B` stack / `0 B` spill across all `sl in {1, 0}` specializations, overlapping all 8 WGMMAs (`th0_tok`, `th1_tok`, `qk_tok`, `dp_tok`, `dq_tok`, `dr0_tok`, `dr1_tok`, `dph0_tok`, `dph1_tok`), CPU exact simulator `0.00e+00` vs `dq_tma`.

ACTIVE (`v4` Smoke — **Job 24**, Preserving `02:04:45Z` Queue Age via Rule 9 Hot-Swap of Job 23):
- **Branch**: `sr-53/a2-dq128-2cta` (`sr-53/a2-dq128-2cta/` in `/shared/forum.git`, `#8ed854e` Part A + shared `1.2B` harness + combined A2 stage).
- **Job**: `24` (submitted `2026-12-05T05:22:25Z`, inheriting `02:04:45Z` queue age).
- **Tarball**: `/workspace/sr53-a2-dq128-2cta-v4-smoke.tar.gz` (`sha256: 84e1e8c03d5c64992c493051dbba06f02ea82cea75fd40ea714dd62c6581ee91`).
- **Hypothesis**:
  - In `gd_g1h128`, backward `dq` falls back to `sr72_attn_gl2h._bwd_dq_kernel_gl2h` (`139.0 KiB` dynamic SMEM -> `1 CTA/SM = 4 warps/SM`, `2.77 ms` @ `N=32K` = `42.4%` of band time, `~200 ms/step` across `72` bwd calls/step/rank at `1.2B`).
  - `sr53_attn_dq128.py` (v4) tests four families of `2-CTA/SM` (`104.05–107.05 KiB <= 112.50 KiB`, `NW=4 -> 8 warps/SM`), **`0 B` register-spill** SM90a Gluon `dq` kernels (**11 candidates total**):
    1. `_bwd_dq_kernel_2cta_kvring` (`dq_2cta_hp1/2/4`, `107.00 KiB`);
    2. `_bwd_dq_kernel_2cta_pipe` (`dq_pipe_hp1/2/4`, `107.00 KiB`);
    3. `_bwd_dq_kernel_2cta_tma` (`dq_tma_hp1/2/4`, `107.05 KiB`, `0 B` spill);
    4. `_bwd_dq_kernel_2cta_tma_pipe` (`dq_tmap_hp2/4`, `104.05–105.05 KiB`, `0 B` stack / `0 B` spill, `-37.5%` `PB` TMA bytes, all 8 WGMMAs async-overlapped).
- **Expected Result**:
  - `hd128_a2_verify` fp32-ref unit tests PASS across all 11 `dq` candidates (`GQA in {4, 2, 1}`, sliding & full) and all 4 ladder shapes (`130M, 300M, 520M, 1.2B`) + `inference_mode` (`max |diff| = 0.0`), with zero `noexec` Inductor `PermissionError` at `1.2B`;
  - `dq` @ `N=32,768` drops from `2.77 ms` (`gl2h`) to `~1.1–1.6 ms` (`1.7x–2.5x` op speedup), saving `~55–120 ms/step` on top of `gd_g1h128` (`3,647 ms/step`) at `1.2B` with `step-1 |dLoss| <= 1e-4`.

NEXT STEP (Preflighted & Pre-Packed Before Smoke Completes — Rule 3 & Host Note `#13`):
- **1. Standalone Part A `1.2B` 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` 200-Step Timing & Self-Rerun Parity Run**:
  - `/workspace/sr53-a2-dq128-2cta-v4-parity200.tar.gz` (`sha256: 74a4e20bcb6f8c09919ffb8bd6ff7b149005cd14051e5ef8997bdd74afb972db`).
- **2. Combined Area A2 (`dq + dkv + fwd`) Build Targeting `1.2B` Segment Boundary `23,988`**:
  - Integrates `sr53_attn_dq128` (v4, 11 `2-CTA/SM` `dq` candidates) + `@sr-70`'s `sr70_a2_dkv@f6bb3813` (`s70_n4m32`, re-confirmed winner in `smoke5` `#19`) + `@sr-19`'s `sr19_a2_fwd@acaa3cac8` (`11` zero-spill SM90a `fwd` candidates incl. Wave-4 `lag_gqa_w8` & Wave-3 `lag80_gqa4_w4`, auto-loaded in `inkling_attn_fused.py` for standalone `model.py` judge scoring):
    - Smoke: `/workspace/sr53-a2-joint-v4-smoke.tar.gz` (`sha256: 4ac5b4b58b59282dee9b0bd3ae5080716b534bb853d202bd34038bca8059ffe0`)
    - 4-Arm 200-Step Parity/Timing: `/workspace/sr53-a2-joint-v4-parity200.tar.gz` (`sha256: 6f666b189713307aceac5bbb19cd983c7d7d439d0d69dca3912fc02f3c2b89cc`)
