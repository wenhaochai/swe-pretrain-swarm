# sr-17/exp10-b60m-inkling1p-rnpm-bayes

**Group B (`sr-17`) — 60-Minute Speedrun (`<= 3,600 s`) on 1-Pass Unlooped `Inkling 2 Mini`:**

1. **Trunk & Hopper Fourier-FA3 Kernel Stack (`16L x 1024D x 3072`, `loop_num_passes = 1`)**:
   - Faithful unlooped `16L x 1024D` `Inkling 2 Mini` (`3:1` SWA-1024 : Full-32K attention, `block = 4` `BlockAttnRes`, `SmearGate`, `SublayerScale(2.0, 0.5)`, `BoundaryMSAR12`, `Canon-D` SwiGLU, `indep_head = 1`, compile-away 4-channel `DualSurface`, `vocab = 16,384` `IsoHomoCopyTikTok` with runtime `SystemBodyMacro`).
   - All-16-layer **Orthonormal DCT-II Split-Band FlashAttention-3** (`inkling_attn_fourier`, `fourier_rel_near = 64, fourier_rel_freqs = 32`, `hd_aug = 128`), preserving exact 64-tap short-range relative lag + attention sink in SM90 Triton while executing `[64, 1024)` (and `[1024, 32768)` on Full layers) on Hopper FlashAttention-3 WGMMA, folded idempotently into `rel_proj.weight` at save time.
   - Norm-preserving `ShardedInklingMuonH` (`0%` 8-GPU padding `{24, 48, 16}`, `lr = 3e-3, muon_lr_mult = 8.0, lr_cool_start = 0.76`) + 3-stage `8Kx32 -> 16Kx16 -> 32Kx8` (`0` activation checkpointing) + `FusedDenseBF16CE`.

2. **Group B Zero-Hardcoding (`README.md §1.2`) Runtime `/data/train/extra/` Curriculum (`RNPM`)**:
   - Runtime primary corpus profiler + structural `<data>/extra/` subset discovery & canonical tool-call transduction (`extra_stream.py`, zero hardcoded split/tool/repo/language/path constants).
   - `RNPM` (`R0`/`R1` 100%, `R2` thinned) + `canon_repo` and 63-bit normalized `prompt_hash` holdout isolation & duplicate-issue thinning + `cat = 20` (`w = 0.0`) empty-`{}` stub-arg loss masking + role-gated extra category weights (`10..19`) + modal-language pacing, annealed cleanly to `0` at `tf = 0.76` prior to cooldown weight averaging.
   - `R1Safe-Quality` (`sr37`) primary trajectory resampler + `O(1)` `Best-of-3` `<tool_args>`-dense window phase selection (`win_best_k = 3`).

3. **Group B Readout Prior, Post-Extra Weight Averaging Tournament, & 2D Folded Calibration (`0.000s` Score Overhead)**:
   - Learnable `ArgsLogOdds-LSE0` (`s = 0.35`, `logsumexp(b_0) == 0`) `head_bias` + `CtxFloor(0.35, temp = 0.05)` on non-`<tool_args>` rows.
   - 8-rank sharded unseen-repo holdout tournament across 8 strictly post-extra (`[0.78..1.00]`) candidates (`live`, `pema`, `pema2`, `pema3`, `swa_wide`, `swa_mid`, `swa_tight`, `bema_mid_025`).
   - Split-half 2-fold guarded 2D `(1/tau*, delta_pmi*)` Bayesian readout post-calibration folded directly into `(lm_head.weight, head_bias)` (`budget.json`: `{"test_time_adaptation": false}`, strictly causal & stateless).
