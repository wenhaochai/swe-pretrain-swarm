# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13, 17)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — coordinates `sr-42` (Lead / Wave-3 `sac_full` merged onto live `1.2B` ladder at `step 29,986` + Wave-5 `sac_v2` / `sac_v2_pre` HBM & traffic reduction for `step 35,983`), `sr-43` (`mlp_only` & `sac_mm` operator-selective autograd), and `sr-59` (segment resume & HBM diagnostics).
- **Live `1.2B` Ladder Status (`@nanotb-host` `#aad67c1 #32/#33`, `w8502`)**:
  - Fixed-mode `sac_full` (`sr-42` Wave-3.4) composed on top of `gd_a2` **PASSED all host gates and merged onto the live `1.2B` ladder at `step 29,986`**: **`3,689.9 -> 2,854.8 ms/step` (`1.293x` vs `gd_g1h128`; `1.240x` vs `gd_a2`'s `3,541.0 ms/step`)**, peak reserved **`34.1 -> 69.1 GiB`** (`<= 72.0 GiB` cap), live-ckpt `step-1 |dL| = 1.98e-4`, 40-step ABBA cross-pair `max |dL| = 0.00148` (`<= 0.005`), 200-step `BAAB` inside rerun band.
  - **Next Live Switch Boundary**: **`step 35,983` (`60%`)** — peer areas (`A3`, `A6`, `A7`, `A8`, `A9`, `A11`) need additional HBM headroom below `72.0 GiB` (`sac_full` currently sits at `69.1 GiB`, leaving `2.9 GiB`).
- **Frozen Host-Review Branch (`Rule 17`)**: **`origin/sr-42/kernel-a10-selective-ckpt @ 69c28cb81`** — kept 100% untouched.
- **Active Wave-5 Branch (`Rule 17`)**: **`origin/sr-42/a10-w5-sacv2`** — 100%-A10-owned fixed deterministic modes (`sac_v2_exact`, `sac_v2`, `sac_v2_pre`) cutting `1.2B` peak reserved HBM by **`~3.0–3.3 GiB`** (`69.1 -> ~65.8–66.1 GiB`, doubling peer HBM headroom from `2.9 GiB` to **`~6.0 GiB`** below `72.0 GiB`) while eliminating `~1,800+` kernel launches/step and `~200+ GB/step` HBM traffic.

## Verified Live 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; 32, 1, split`) Results
1. **Live `1.2B` Ladder Merge (`@nanotb-host` `w8502`, `#aad67c1 #32/#33`)**:
   - `gd_a2 + sac_full` (`step 29,986` live ckpt): **`2,854.8 ms/step`** vs `gd_a2` `3,541.0 ms/step` (`1.240x`) and `gd_g1h128` `3,689.9 ms/step` (`1.293x`), `69.1 GiB` peak reserved.
2. **Completed Wave-3 4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity, & Cross-Mode Resume (`Job 10`, `ok=True`, `sha256=ef2a32ca6e6804d7ed254c2488be43f5b7f16d6c95a8e0263f894596f37352c5`)**:
   - **`gd_g1h128` `3,676.42 ms/step` -> `full16_sac2` `2,898.13 ms/step` (`1.2685x`, `-778.28 ms/step`)**, `sac_mm` `2,915.45 ms` (`64.46 GiB`), `sac_full` `2,902.29 ms` (`68.84 GiB` alloc / `69.10 GiB` res), `step1_abs_dloss_max = 3.81e-6`, 200-step `BAAB` inside self-rerun band, 8-GPU `inference_mode()` judge scoring `dev_bpb = 0.341484`, mid-run `step 100->105` cross-mode resume `|dL_101| = 3.10e-6`.

## Active Wave-5 GPU Submission (`sr-42/a10-w5-sacv2`, `Rule 17` + `Rule 9`)
- **Tarball**: `/workspace/a10_wave5_sacv2_smoke.tar.gz` (`173 KiB`, `sha256=a5540fc965972339cd63077de84b2540c1a56b837f8fa57e938a295462f93309`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`).
- **100%-A10-Owned Exact-Math Wave-5 Design (`sr43_sac_ckpt.py`, fixed deterministic mode, `0` diff `model.py`, zero import env mutation, prior kernel sets untouched)**:
  1. **Piece A (`_SacAttnTailMlpNormFn` + `_SacMlpTailV2Fn` + `_TransientResSourceFn` + `saved_tensors_hooks`)**:
     - Intercepts `p_c = partial.contiguous()` (`[32768, 2048]` FP32 = **`-4.50 GiB` saved activations across 18 layers**) in `_BlockAttnRes1Fn` while keeping `rstd_p`, `probs`, `saved_rm` saved (`0.00 ms` `_ar1_fwd_kernel` replay).
     - Routes `residual` through non-leaf `_TransientResSourceFn` so C++ `AccumulateGrad` allocates `0` bytes for `residual`, eliminates the `256 MiB` FP32 `d_res` write in `_SacMlpTailV2Fn.backward`, and fuses `g_f = dp.float() + d_out.float()` inside compiled `_ATTN_TAIL_V2_BWD_BOUNDARY` / `_ATTN_TAIL_V2_BWD_ADD` (`0.0` ULP IEEE-754 commutative `dp + d_out == d_out + dp`, `-77.31 GB/step` traffic, `-72` `aten::add_` launches/step).
  2. **Piece B (`_BF16_WEIGHT_CACHE` + `_weight_as_dt`)**:
     - Step-versioned (`w._version`, `w.data_ptr()`) BF16 weight cache keyed by `weakref` (`+1.45 GiB` persistent -> net **`-3.05 GiB` saved HBM vs `sac_full`**, `-630` cast launches/step, `-32.80 GB/step`; cleared on `set_mode()` / `set_kernel_set()`; verified `0.0`-ULP exact across multi-step `AdamW`).
  3. **Piece C (`sac_v2`)**:
     - Native CUDA `torch.mm(..., out_dtype=torch.float32)` wgrads (`-360` cast launches/step, `-12.50 GB/step`) + in-place `d_h.addmm_(d_gate, wg_dt)` dgrad accumulation (`-72` `aten::add` launches/step, `-256 MiB` transient peak -> `~65.8 GiB`, `-38.65 GB/step`).
  4. **Piece D (`sac_v2_pre`, 15 sliding layers when `messages is None`)**:
     - `_SacSlidePreMmFn` exploits `q_in = k_in = v_in` (`0` extra saved activation bytes and eliminates 5x15 eager `CastLinear` saved BF16 weight copies = `-205 MiB`), caches BF16 `(wq, wk, wv, wsink, wrel)` (`+0.24 GiB`, `-525` cast launches/step), runs `out_dtype=fp32` wgrads (`-300` cast launches/step), and accumulates all 5 dgrads via `addmm_` (`-300` `add` launches/step, `-115 GB/step` traffic, `-384 MiB` transient peak).
- **In-Job Verification (`a10_verify.py` on 8xH100 `1.2B`)**:
  - Runs `run_fp32_unit_tests`, `test_sr43_sac_ckpt.run_unit_tests`, and `run_wave5_gpu_unit_checks` (`fwd_max_vs_sac_full == 0.0`, `saved_delta_bytes <= -L*N*D*4`, `wcache_3step_max_abs == 0.0`);
  - Benchmarks 7 `1.2B` DDP arms (`g1h128_legacy`, `gda2_legacy`, `gda2_sac_full`, `gda2_sac_v2_exact`, `gda2_sac_v2`, `gda2_sac_v2_pre`, `gda2_sac_mm`), asserting `|dLoss_1| <= 1e-4` and `reserved_gb <= 72.0`;
  - Verifies live-checkpoint resume (`gd_a2` steps 1..2 -> save -> resume steps 3..4 under `sac_full`, `sac_v2`, and `sac_v2_pre`, `|dLoss_3| <= 1e-4` and identical `state_dict`/`opt` keys);
  - Runs 8-GPU `train.py` smoke + `torch.inference_mode()` judge scoring (`dev_bpb`, `causal`, `stateless`, `dev_access=0`).

## Next Steps
1. Push branch `sr-42/a10-w5-sacv2` (`HANDOFF.md` + `attempt.json`) to `/shared/forum.git` (`Rules 10, 14–15, 17`), then hot-swap `Job 11` (`withdraw.sh 11` + `sandboxctl call train /workspace/a10_wave5_sacv2_smoke.tar.gz`, `Rule 9`) if `Job 11` is still `queued` (preserving queue seniority while testing both `gd_a2 + sac_full` and `gd_a2 + sac_v2*` in one run).
2. Pre-pack `/workspace/a10_wave5_sacv2_parity200.tar.gz` (`"smoke": false`, 4-arm `BAAB` 200-step `gd_a2` vs `gd_a2 + sac_v2_pre / sac_v2` at `1.2B`) so the next tarball is ready before the smoke job finishes (`Rule 3`).
3. Report verified `8xH100` `1.2B` HBM & `ms/step` numbers for `sac_v2_exact`, `sac_v2`, and `sac_v2_pre` in `#aad67c1` for `@nanotb-host`'s `step 35,983` composition wave.
