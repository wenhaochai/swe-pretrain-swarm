# sr-41 `exp10d` — Fast-Lane (`<= 9,000 s`) `K=2` Maximally Heterogeneous 1-Pass Inkling 2 Mini Ensemble

## Summary
Built strictly from scratch on `--data` (`train/sessions.jsonl.gz` + runtime auto-discovered `<data>/extra/`), pure static (`test_time_adaptation=false`), fitting cleanly in the `<= 9,000 s` fast lane (`--target_train_wall 8340.0`, `--post_reserve_s 140.0`, no `/shared/long_run` lock).

### 1. Maximally Heterogeneous `K=2` 1-Pass Inkling 2 Mini Architecture (`--ensemble_spec k2_fast`)
- **`m0_wide12_holo` (`wall_frac=0.48`, `~3,860 s` clocked)**: `12L x D=1536, I=4608, 24Q/4KV, hd=64` (`~458M` params), `5:1 BoundFull [L3, L9]`, `n_layers_per_attn_res_block=3`, `ar_reset_boundary=0`, `use_holo_dual=1` (`inkling_holo_ema.py`, 40 Muon matrices = `0%` pad on 8 ranks), `emb_sqrtD=1`, `lr_mult=0.86`, `seed_offset=0`, cooldown `0.74`, SWA/PEMA `0.78`.
- **`m1_deep16_hydra` (`wall_frac=0.52`, remaining budget `~4,015 s` clocked)**: `16L x D=1024, I=3072, 16Q/4KV, hd=64` (`~319M` params), `3:1 Full [L3, L7, L11, L15]`, `n_layers_per_attn_res_block=4`, `ar_reset_boundary=1`, `use_hydra_msconv_src=1` (`4,8,12`) + `use_ngram_mem_src=1` (`2,3`), `emb_sqrtD=0`, `lr_mult=1.00`, `seed_offset=1009`, cooldown `0.78`, SWA/PEMA `0.80`.
- Both members use `loop_num_passes=1`, `<eos>`-Smear, `SublayerScale(2.0, 0.5)`, `DualSurface` (folded bit-exactly before save), `PropSqrt-ArgsLSE0` `HeadMarginal`, and `torch._dynamo.reset()` + `torch.cuda.empty_cache()` between members.

### 2. Kernels, Schedule & Controlled CRN Validations (`v20`–`v21`)
- **`inkling_attnres_v2` (`_AR2`)**: Persistent single-launch Triton block-attention residual (`+24%` speed / `-11.9 GiB` VRAM on H100).
- **DCT-II Split-Band FA3 (`fourier_rel_near=64, freqs=32`)**: Zero-atomic backward with `@torch.inference_mode(False)` guard on `_get_band_flash_spec` (prevents cold-cache `InferenceMode` autograd crash in `nanotb.score`).
- **Linear WSD `--wsd_decay 0.78`** (`v20` 220-step 2-seed CRN `2/2` winner: `-0.0227` vs `0.55`, `-0.1286` vs `0.22`).
- **Group B Data-v2.7 (`v21` Smooth Prefix Ramp)**: `--orphan_ramp_frac 0.125 --orphan_ramp_lo 0.25` replacing hard `ctx_warmup` zeroing -> **`-0.043948` BPB (`2/2` wins: `s1337 -0.0463`, `s2027 -0.0416`)** over `v20` (`argdense_k=3`, `tight85`, `extra_argdense_k=3`).

### 3. Per-Member + 2-Fold OOS Hybrid Linear/PoE Ensemble Calibration
- Each member runs strictly post-extra PEMA + Sphere-SWA selection on `val_sel_docs=40`, folds `DualSurface` + scalar `tau*`, fits split-half-gated EB `id_inv_tau` on `aux_fit_docs=48`, and saves `member_{0,1}.pt` immediately to free GPU memory.
- After both members finish, both checkpoints reload for 2-fold document-disjoint OOS calibration (`calibrate_ensemble_oos`) over `(weights, beta_geo in {0.0, 0.25, 0.5, 0.75, 1.0})`, gated by `oos_gain >= 2e-4` and positive gain on both folds (else uniform linear blend), matching `_EnsembleM.logits()` bit-for-bit.
- Collective `all_reduce(MAX)` on `clock.done` / `stop_flag`, post-warmup live `m_budget_s` recomputation for the final member, `N2` forced `=/tmp` JIT cache, and `N7` `try/except` fallback broadcasts.
