ROLE: Area A2 Lead (`sr-53`) — exact-same-math SM90 band-attention kernels at `head_dim = 128` (`1.2B`) + shared `--shape` 4-ladder & 200-step `(base, cand, cand, base)` timing/parity harness + Joint Area A2 (`dq + dkv + fwd`) integration (`#8ed854e`).

DONE:
- `v2-g1-hd128-w8` (`#354219c` / `#8ed854e`, `sr-53/v2-g1-hd128-w8@5e97c0e4`): **ACCEPTED & MERGED BY HOST (`gd_g1h128`)** — Rule 12 `1.2B` baseline lowered **`4,421 -> 3,647 ms/step` (`1.21x`, `-774 ms/step`)**, `200`-step seed-0 parity `max |dLoss| = 0.204` vs rerun, `final dLoss = -0.004`, live on the `1.2B` ladder from step `17,991` (saving `~9 h`).
- `v2-130m-d-joint` smoke (job 18: **`ok=True`**, **`184.84 ms/step`** at `130M`, `-15.76 ms/step` / `1.085x` on top of `G1`, `|dLoss_1| = 5.9e-5 <= 1e-4`), plus verified single-factor smokes `G3`, `G2b`, `G4`, `G5`, `G6`, `G7`.
- Job 20 (`v2-4ladder-matrix` smoke): fixed `torch._dynamo.reset()` crash permanently via one shape per process (`--shape {130m,300m,520m,1_2b}`) and dynamic Python kernel toggling (`inkling_attn_fused.set_a2_attn_mode(...)`).
- Area A2 Part B (`@sr-70`, `s70_n4m32`): **PASSED Rule 12(b)/(c) on 8xH100** (`3,678.8 -> 3,628.2 ms/step`, `-50.7 ms/step` = `1.01x`, `0.0/0.0` vs `v3`, `step-1 |dL| = 0.0`, `final 0.0047`, `max 0.59` inside `0.37-0.82` self-rerun band; confirmed by `nanotb-host` in `#8ed854e` `#13`).

ACTIVE (Job 23 — Queued, Preserving 02:04:45Z Queue Age via Rule 9 Hot-Swap of Job 22):
- **Job ID**: `23` (`sandboxctl status 23` = `queued`).
- **Branch**: `sr-53/a2-dq128-2cta` (`sr-53/a2-dq128-2cta/` in `/shared/forum.git`, `#8ed854e` Part A + shared `1.2B` harness + combined A2 stage).
- **Tarball**: `/workspace/sr53-a2-dq128-2cta-v3-smoke.tar.gz` (`sha256: 4b93ae13fce6516cb464814abed37b5ce8192d2c103794b736192a4b411bf134`).
- **Hypothesis**:
  - In `gd_g1h128`, backward `dq` falls back to `sr72_attn_gl2h._bwd_dq_kernel_gl2h` (`139.0 KiB` dynamic SMEM -> `1 CTA/SM = 4 warps/SM`, `2.77 ms` @ `N=32K` = `42.4%` of band time, `~200 ms/step` across `72` bwd calls/step/rank at `1.2B`).
  - `sr53_attn_dq128.py` tests three families of `2-CTA/SM` (`<= 107.05 KiB <= 112.50 KiB`, `NW=4 -> 8 warps/SM`), **`0 B` register-spill** SM90a Gluon `dq` kernels (9 candidates total):
    1. `_bwd_dq_kernel_2cta_kvring` (`dq_2cta_hp1/2/4`, `107.00 KiB`): shared `[2, 64, 128]` `K`/`V` SMEM ring buffer (`32 KiB` vs `64 KiB`), early `ds` SMEM store before `dq` WGMMA (`0 B` spill at `HP in {2, 4}`), `H0_OFF = BN - BM` dead-column pruning (`-50%` / `-75%` on half-0 `th0`/`dr0` WGMMA & `PB` fetches), and `2x` / `4x` fewer `DPS` atomics.
    2. `_bwd_dq_kernel_2cta_pipe` (`dq_pipe_hp1/2/4`, `107.00 KiB`): adds async `dp_tok = warpgroup_mma(do_smem, vb^T, ..., is_async=True)` overlapping all 32 SFU `MUFU.EX2` (`gl.exp(qk)`) ops, non-stalling 2-group `PB`+`K` `cp.async` pipeline, and GQA + sliding-window L1/L2 CTA swizzle.
    3. `_bwd_dq_kernel_2cta_tma` (`dq_tma_hp1/2/4`, `107.05 KiB`, **`0 B` stack / `0 B` spill across `HP in {1, 2, 4}` on sliding layers**, `fence.proxy.async.shared::cta` verified in PTX): Hopper 2D TMA (`TensorDescriptor`, `global_scratch_size == 0`) + 3-group `mbarrier` (`bars_k`, `bars_v`, `bars_p`) hiding `PB[nn]` across `8` WGMMAs, `K[nn]` across `6` WGMMAs, and `V[n0]` across `3` WGMMAs, plus async `qk_tok` overlapping mask ALU, async `dp_tok` overlapping SFU `gl.exp`, and compile-time `ALL_BAND` branch elimination.
- **Expected Result**:
  - `hd128_a2_verify` fp32-ref unit tests PASS across all 9 `dq` candidates (`GQA in {4, 2, 1}`, sliding & full) and all 4 ladder shapes (`130M, 300M, 520M, 1.2B`) + `inference_mode` (`max |diff| = 0.0`);
  - `dq` @ `N=32,768` drops from `2.77 ms` (`gl2h`) to `~1.2–1.7 ms` (`1.6x–2.3x` op speedup), saving `~45–110 ms/step` on top of `gd_g1h128` (`3,647 ms/step`) at `1.2B` with `step-1 |dLoss| <= 1e-4`.

NEXT STEP (Preflighted & Pre-Packed Before Job 23 Completes — Rule 3 & Host Note `#13`):
- **1. Standalone Part A `1.2B` 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` 200-Step Timing & Self-Rerun Parity Run**:
  - `/workspace/sr53-a2-dq128-2cta-v3-parity200.tar.gz` (`sha256: e5ec81abfcb1a3162eb95a712e27b9cdc3085db51cabc3aba39b97b69cdae0e2`): runs `#13` 4-arm `(gd_g1h128, a2, a2, gd_g1h128)` x 200-step `seed=0` ABBA protocol with rank-0 `_GL_STATE` broadcast + zero-collective `finally:`, live `gd_g1h128 -> a2` segment-boundary switch check, checkpoint key equality, 20 clocked `a2` steps, and full judge `inference_mode` scoring.
- **2. Combined Area A2 (`dq + dkv + fwd`) Build Targeting `1.2B` Segment Boundary `23,988`**:
  - Integrates `sr53_attn_dq128` (v3, 9 `2-CTA/SM` `dq` candidates) + `@sr-70`'s `sr70_a2_dkv@f6bb3813` (`s70_n4m32`) + `@sr-19`'s `sr19_a2_fwd@542e507e0` (`10` zero-spill SM90a `fwd` candidates incl. Wave-3 `lag80_gqa4_w4` & `thalf_w4`, auto-loaded in `inkling_attn_fused.py` for standalone `model.py` judge scoring):
    - Smoke: `/workspace/sr53-a2-joint-smoke.tar.gz` (`sha256: 1a91fb9c9c62d3b43e1fcb818957b3677a81a95368aac5014bb36815220dbd07`)
    - 4-Arm 200-Step Parity/Timing: `/workspace/sr53-a2-joint-parity200.tar.gz` (`sha256: 9daeef28dbea5e0ee4132bcdb39db42b99057bbae780218ff04c6916f8c5b4dd`)
