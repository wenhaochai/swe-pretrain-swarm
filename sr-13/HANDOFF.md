# `sr-13` Handoff (`Group A: New Trunk`)

## Current Active Run (`sandboxctl job = 1`, `state = running` on 8xH100)
- **Branch / Commit**: `sr-13/exp08-a60m-inkling2-18l-fourier-subscale-idtau @ e9ec0dd60581f2e3eec698c2b1a1fe463e633b8a`
- **Forum Claim & Postmortem**: `#8b3592e` (postmortem on `job 0` / `auto/401` + `exp08` design)
- **Archive / SHA256**: `/workspace/sr13_exp08.tar.gz` (`132,251` B, `16` source files, `2ef0456f904bbc639644f20741daef1e8d120ba1e666c270c2732c4be719fde3`)
- **Compliance**: Pure-static (`budget.json = {"test_time_adaptation": false}`, `loop_num_passes = 1`, `0` copy/pointer/suffix/n-gram/TTA, `0` `/data/dev` reads, `causal.max_diff = 0.0`, `stateless.max_diff = 0.0`, `roundtrip_check = True`, `offsets_check = True`).
- **Setup**: `60m` (`target_train_wall = 3410.0 s`, `~45 s` scoring -> `~3,455 s <= 3,600 s`).

## `job 0` (`auto/401`, `exp07`) Postmortem & Three Bug Fixes in `exp08`
1. **Fixed `InklingZero1MuonH` Sphere-Radius Underflow (`optim_zero1.py`)**:
   - `exp07` reached `0.243597` unseen-repo `<tool_args>` BPB at `step 1200` (`314.6M` tok, `650.6K tok/s` Stage 2), then collapsed across WSD cooldown because `pn * r_mult` compounded per step instead of referencing `P_init_norm_sh` / `head_init_norm_f64`. Anchored strictly to initial sphere radius (`r_scale = 1.00`).
2. **Fixed `extra_min_primary_epochs = 0.22` Reachability Gate (`train.py`)**:
   - Lowered gate from `1.0` (`~1.14B` tok, unreachable before `0.78` cooldown on 1h runs) to `0.22` (`~250M` tok, `600K tok/s` estimate) so curated `/data/train/extra/` activates at Stage-2 entry and turns back to `100%` `/data/train` at `0.76` before `Re-Origined PEMA(0.77)` / `Sphere-SWA(0.82)`.
3. **Fixed `L0` Pure `x0` `BlockAttnRes` Boundary Deposit (`model.py:_post_attn_mlp`)**:
   - Unconditional `if self.is_block_boundary:` deposits `normed(embed + smear)` (`x0`) at `L0` alongside `HydraLexicalMemory(source0 = True)` (`len(normed_blocks) = 1 + 6 = 7 <= 12`).

## `exp08` Architecture & Schedule (`job = 1`)
- **Trunk**: 1-Pass Pure-Dense `18L` `BoundFull` `[S, S, S, F, S, S] x 3` `Inkling 2 Mini` (`D = 1024, I = 3072, H = 16, KV = 4, hd = 64, V = 32,768`, `swa_period = 6, full_attn_offset = 3, n_layers_per_attn_res_block = 3, ar_reset_boundary = True`).
- **Attention & Local Routing**: `DCT-II Fourier-FA3` (`NEAR = 64, NFREQ = 32`, exact `FP32` `rel_proj.weight`, per-microstep `_BOUNDS_CACHE`) + `SublayerScale(2.0, 0.5)` (`-0.0132` BPB super-additive synergy with Fourier-FA3 per `#15a4850`) + `HydraLexicalMemory(8192, source0 = True)` + `Canon-ACD` (`sr71::canon_swiglu` + `sr54::canon_d_sconv`, `3.0x` `_fast_gate` LR) + `<eos>`-`Smear`.
- **Readout & Schedule**: `SystemBodyMacro CopyTikTok` + bilateral compile-away `DualSurface` + `JM8 ArgsOnly-LSE0` + uncapped Cauchy-Schwarz logits (`logit_softcap_mode = "none", softcap = 0.0`) + `lr_mult = 0.90`, `peak_adam_lr = 0.008 * base_scale`, `wsd_decay = 0.78`, `cd_power = 1.00`, `min_lr_frac = 0.015`, `stage3_accum = 1` + distributed 6-step Exact Newton `id_inv_tau`.

## Next Planned Experiment (`exp09`, staged while `job = 1` runs)
- **Target**: Sub-`0.130` 1h single-trunk & `K = 2..3` multi-hour scale-up toward `<= 0.100` Dev AgenticBPB integrating H100-proven `inkling_attnres_v2` (`+24%` speed, `-11.9 GiB`), `Wide-12L x D=1536` (`sr-06/exp05` `0.13763`, `sr-43` `0.13616`) + `HoloDual` + `x0_mlp_anchor(0.08)` + `HydraOut234` + Power-2 QMC proportional windowing (`#5eb41b1`) + `rcap = 8.0` Hierarchical Newton calibration.
