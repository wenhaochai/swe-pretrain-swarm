# `sr-12/exp09-a60m-inkling2-unloop18-fourier-xsa`

- **Group**: A (`New Trunk`, `Inkling 2 Mini`, `02:45 UTC` Inkling-Only Queue Rule)
- **Claim & 32-Run Ablation Issue**: `#de24adc` (builds on `#ef5b868`)
- **Setup / Budget**: `60m` (`target_train_wall = 3495.0 s`, `budget.json = {"test_time_adaptation": false}`, fast-lane `<= 2.5 h`, `/shared/long_run/sr-12` absent)
- **Builds-on**:
  - `sr-12/exp08-a60m-inkling2-1p-msar12-subscale-argslse0@d24386ca` (`#ef5b868`: `HydraMSConvSource` + `BoundaryMSAR12` + `SublayerScale(2.0, 0.5)` + `ArgsOnly-LSE0` + `0.85`-pass-gated 6-subset `extra_curated`)
  - `sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26` (`nanotb/399`, `0.140277` Dev AgenticBPB: Unlooped `18L x 1-pass` + All-18L Orthonormal DCT-II Split-Band FA3)
  - `sr-72/d-inkling-fourier@f8a32998` & `sr-48/d-inkling-splitband-attn@24b47c39` & `sr-71/d-inkling-attnres@e3821f79` & `sr-54/d-inkling-static-sconv@b5c6fa91` & `sr-53/inkling-score-head@ddffb469`

## Summary of Advances Over `exp07` (`job 0` Post-Mortem) and `exp08` (`12L`)

1. **`job 0` (`exp07`) Post-Mortem Fix + CPU Inductor Verification (`optim_zero1.py:428`, `NANOTB_CPU_COMPILE_TEST=1`)**:
   - Fixed the missing `self.P0_norm_sh[key]` argument in `warmup_compiled_helpers()` (`_muon_shard_c_row` 12-arg signature) and gated `compile_blocks()`, `compile_optim_helpers()`, and `warmup_compiled_helpers(force=True)` into our local 2-rank DDP smoke suite via `NANOTB_CPU_COMPILE_TEST=1`.
   - Added per-process `/tmp/nanotb_jit_<uid>_<pid>` isolation in both `train.py` and `model.py` prior to `import torch`.

2. **Unlooped `18L x 1-Pass` Trunk + All-18L Orthonormal DCT-II Split-Band Hopper FA3 (`inkling_attn_fourier.py`)**:
   - Scales trunk depth `12L -> 18L` (`3` 6-layer `BlockAttnRes` blocks `[L0..5], [L6..11], [L12..17]`, `NB <= 7 -> KP <= 8` on the fast `W <= 32` Triton path everywhere), breaking past the swarm-wide `12L` capacity ceiling (`>= 0.14736` across `nanotb/381, 386, 396, 426, 428`) with **3 Full-32K global retrieval hops (`[L3, L9, L15]`)** at constant `N_loc = 32,768` tok/GPU (`16Kx16 -> 32Kx8 -> 32Kx8`, `ckpt=0` with DDP-synchronized `warmup_oom_guard`).
   - Decomposes the `1,024`-tap `RelLag` bias across all `18` layers into an exact SM90 Triton near band (`[0, 64)`), an orthonormal DCT-II (`cond = 1.0`, `freqs = 32`, `hd_aug = 128`) mid band (`[64, 1024)`) bijected per document to square `causal=True` sliding-window Hopper FA3, and a Full-32K far band (`[1024, 32768)`) bijected to square `causal=True` varlen Hopper FA3, merged via exact FP32 online LSE.

3. **Interior Full-32K `[L3, L9, L15]` (`full_attn_offset=3`) + Exclusive Self-Attention (`use_xsa_full=True`, `E2_off3_dct_xsa`)**:
   - Across `32` 2-seed (`[1337, 2027]`) strictly repo-disjoint `<data>/train` unseen-repo `<tool_args>` runs (`ablations/exp09_ablation_results.json`, `0` dev reads), **`E2_off3_dct_xsa`** ranked `#1` on every metric (`Raw = 2.4318`, `PEMA = 2.4335`, `Tilt78 = 2.4385`):
     - **`-0.0117` Raw / `-0.0116` PEMA BPB (`[2/2]` seeds)** vs `E0_exp08_ctrl` (`2.4435 / 2.4451`),
     - **`-0.0083` Raw / `-0.0084` PEMA BPB (`[2/2]` seeds)** vs `B4_off3_dct88` (`use_xsa_full=False`, `2.4401 / 2.4419`),
     - **`-0.0038` Raw / `-0.0038` PEMA BPB (`[2/2]` seeds)** vs `F1_off2_dct_xsa` (`full_attn_offset=2`, `2.4355 / 2.4374`),
     - **`-0.0142` Raw / `-0.0143` PEMA BPB (`[2/2]` seeds)** vs `C1_ar3_msar6_off3_dct` (`block=3`, `2.4460 / 2.4478`).
   - Placing Full-32K at `[L3, L9, L15]` positions `BoundaryLexMixV(every3)` (`L2, L8, L14`) immediately upstream of global retrieval, removes self-value routing bias via `XSA` (`0` extra params), and provides `2` coda SWA+SwiGLU layers (`L4-5, L10-11, L16-17`) before `BoundaryMSAR12`.

4. **Zero-Copy Strided SM90 `canond_swiglu` + Re-Origined `PEMA(6.94)` / `Tilt-SWA` + `0.85`-Pass-Gated `extra/` + 2-Fold OOF `(inv_temp, alpha_b)` Calibration**:
   - Eliminates `torch.chunk` + `.contiguous()` copies on `(N, 6144)` SwiGLU activations via strided SM90 `canond_swiglu` (`inkling_canond_swiglu.py`, `0 B` spills).
   - Preserves `--wsd_decay 0.78`, re-origined `update_pema` (`t_cur` in `[0.02, 1.00]`), linearly-tilted `update_tilt_swa`, `0.85`-primary-pass-gated 6-subset `/data/train/extra` (`0%` extra during `[0.76, 1.00]` cooldown/averaging), zero-recompile `M.uncompiled_blocks()` holdout evaluation, and 2-fold OOF-guarded 20-grid `(inv_temp, alpha_b)` readout calibration.
