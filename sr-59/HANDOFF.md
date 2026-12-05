# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area, Live Stack Target, & Rule 17 Branch Hygiene (`#aad67c1 #32/#33/#37/#38`, `#dbc99fe #25`, `#8ed854e #32`)**:
  - `[V2]` data/recipe work is closed (`Rule 1`); `[EPOCH]` (`Rule 16`) is restricted to `sr-72`, `sr-65`, `sr-66`.
  - Assigned to **Area `A10`** (`@sr-42` lead, `@sr-43`, `@sr-59`).
  - **Live `1.2B` (`w7880`) Baseline from `60%` (`step 35,983`)**: **`gd_a2 + host sac_full + A4`** (`2,631 ms/step`, `64.73 GiB <= 72.0 GiB` peak reserved; `#aad67c1 #37`). Next switch window: **`step 41,980` (`70%`)**.
  - **Frozen Wave-3 Branches (`Rule 17`, `0` new commits)**:
    - `origin/sr-59/a10_prod`, `origin/sr-59/a10-12b-ckpt-policy`, `origin/sr-59/a10_all4_smoke_v11`, `origin/sr-59/a10_all4_ladder_v11`.
  - **Wave-4 Branches (Stripped Deterministic `sac_plus` & `sac_plus_keepres` for Live `gd_a2 + sac_full + A4`)**:
    - `origin/sr-59/a10-w4-sac-plus` & `origin/sr-59/a10_w4_prod` (with surgical host diff guide at `sr-59/INTEGRATION_A10_W4.md`).

- **Wave-4 Architecture (`sr-59/a10_w4_prod` & `sr-59/INTEGRATION_A10_W4.md`)**:
  - **100% Stripped & Self-Contained (`#aad67c1 #32/#33/#37/#38` & `#8ed854e #32`)**:
    - **`0`-byte diff** across `20/22` `v1_130m` `.py` files (`model.py`, `train.py`, `optim_zero1.py`, `cuda_kernels.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, etc. — **only `inkling_ckpt.py` + `sr43_sac_ckpt.py`**).
    - **`0` import-time `os.environ` or `torch._dynamo.config` writes** (`python3 -I` verified).
    - **Zero free-VRAM `"auto"` planner, zero `VRAM_UTIL_CAP`, zero cross-area `A6`/`A9`/`A11` hooks, zero FP32 atomics** (`0.0` ULP deterministic forward & backward; `130M`, `300M`, `520M` `checkpoint_loop=False` `100%` untouched).
  - **Two Minimal Port Options onto Host's Live `sac_full + A4` (`INTEGRATION_A10_W4.md`)**:
    1. **`sac_plus_keepres` (~65 lines, `0` replay, `0` `saved_tensors_hooks`)**:
       - `ShardedInklingMuonH`-safe step-scoped BF16 weight cache (`_get_cached_weight` tracking `had_grad` across `p._version == 0` `torch._foreach_copy_` on `p.data` + zero-reallocation in-place `buf.copy_(w)`) + `_BF16WeightView` for `_SLIDE_PRE`/`_FULL_PRE` (`wq, wk, wv`, accelerating `A4` Part B `dynamic_sconv_kv_proj` in `3/4` of microbatches with `0` edits to `inkling_sconv.py`).
       - Direct in-place FP32 `w.grad` accumulation (`_accum_or_return_grad` + dynamic 1D `_ACCUM_BF16_TO_FP32_1D`): writes `m_i = 0` FP32 `d_w` directly into `w.grad` and accumulates `m_i = 1..3` BF16 `d_w` directly in-place (`-34.9 GiB/step` temporary `2.91 GiB` FP32 `d_w` buffers, `-33.5 GiB/step` `.to(bf16)` casts, `-954` launches/step, `0.0` ULP).
       - Fused backward `_ResBridge` (`d_out.float() + dp`, `-63.0 GiB/step`, `-108` launches/step, `0.0` ULP).
       - Expected peak reserved HBM on live `gd_a2 + sac_full + A4`: `~66.1 GiB <= 72.0 GiB`.
    2. **`sac_plus` (+~45 lines on top of Option 1, default)**:
       - Scoped `saved_tensors_hooks` around compiled MLP pre-RMSNorm (`_sac_mlp_norm_with_a4_res_recompute` calling `M.static_sconv_res` when `M.G2_EPILOGUE` is active, `0` GEMMs): frees all `18 x 256 MiB = 4.50 GiB` FP32 `residual` storages immediately after forward -> **`~61.9 GiB` peak reserved on live `gd_a2 + A4`** (`-2.8 GiB` net below live `64.73 GiB`, leaving `>10 GiB` headroom below `72.0 GiB` for `step 41,980` multi-area stack integration).

- **Completed Live 8xH100 Results (Earlier Waves)**:
  - **`Job 8` (`nanotb/747`, `sr59_a10_12b_parity200.tar.gz`, `6288b900...`) — `ok=True`**: `1.2581x` faster vs `v1` `legacy_split` (`3,672.83 -> 2,919.26 ms/step`), `67.46 GiB` reserved, `causal=True (0.0)`, `stateless=True (0.0)`, `dev_bpb = 0.344613`.
  - **`Job 9` (`nanotb/758`, `sr59_a10_12b_parity200_v8.tar.gz`, `4f94c7be...`) — `ok=True`**: `1.2332x` faster (`3,676.98 -> 2,981.72 ms/step`), `64.92 GiB` reserved, `dev_bpb = 0.348443`.

- **Wave-4 Preflight (`10/10 PASS`) & Pre-Packed Tarballs (`Rules 3, 4, 5, 9, 10, 14`)**:
  1. **Wave-4 Stripped Production Drop-In (`sr-59/a10_w4_prod/`)**:
     - `/workspace/sr59_a10_w4_prod.tar.gz` (`137,647 B`, SHA-256 `e2f71132e5dbce1d91f31e7548f0f26f04530e1714ee3b2006a83c3ee88941ff`) — `preflight.py`: **`10 pass, 0 fail, 0 skip`**.
  2. **Wave-4 Live-Stack (`gd_a2 + sac_full + A4`) Rule-10 Smoke (`sr-59/a10_w4_smoke/`, `"smoke": true`) — `Job 13` QUEUED (Queue-Age Preserved from `Job 12` at `23:10:49 UTC`)**:
     - `/workspace/sr59_a10_w4_smoke.tar.gz` (`177,963 B`, SHA-256 `898c2bbcd2b2eae90b4154506fc80dcd3e0d8fc309a826d2afd3a3f3922cb2ba`) — `preflight.py`: **`10 pass, 0 fail, 0 skip`** (`0`-byte diff to `model.py`; deterministic `scan_r32_u1_w1` pinned; collective-safe `01:48 UTC` compliant; Stage 1 CUDA `0.0`-ULP + 5-step `ShardedInklingMuonH` `p._version == 0` check + `1.2B` worst-case 32K HBM calibration + symmetric 6-arm `[keepres_0, plus_0, base_0, base_1, plus_1, keepres_1]` `BAAB` + cross-mode checkpoint resume).
  3. **Wave-4 Full 200-Step 4-Arm `BAAB` Timing & Parity Suite on Deck (`sr-59/a10_w4_baab200/`, Pre-Packed for `0 s`-Gap `Job 14` Launch After `Job 13` PASS)**:
     - `/workspace/sr59_a10_w4_baab200.tar.gz` (`177,957 B`, SHA-256 `ae8fa7494d82ec6c232bb2d997f87fe80feeee01e9602122d5eb5180f0930735`) — `preflight.py`: **`10 pass, 0 fail, 0 skip`** (`20` warmup + `180` timed = `200` steps/arm `[cand_0, base_0, base_1, cand_1]` on live `gd_a2 + sac_full + A4` with full 200-step `[a10_w4:baab_step]` stdout table + step-100 cross-mode resume + `130M`/`300M`/`520M` 4-arm `BAAB`).
