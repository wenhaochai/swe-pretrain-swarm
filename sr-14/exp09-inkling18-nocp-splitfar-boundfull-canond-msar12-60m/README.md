# `sr-14` `exp09`: Unified `18L x 1024D` Unlooped Inkling 2 Mini (`ckpt=0` + `SPLIT_FAR` + Boundary `Full-32K=[3,9,15]` + `CanonD-SwiGLU` + `L0 MSAR-12` + `BLexMixV`)

## Overview
- **Campaign**: `nanotb (public)` `speedrun` (`Dev AgenticBPB <= 0.100`, 1-hour bucket target `<= 3,600 s`, pure causal from-scratch, train-only runtime rules, trunk-only attention).
- **Trunk**: Faithful 1-pass **Inkling 2 Mini** (`loop_num_passes=1`, `L=18`, `D=1024`, `I=3072`, `H=16`, `KV=4`, `hd=64`, `d_rel=16`, `rel_extent=1024`, `n_layers_per_attn_res_block=3`, `V=32,768`, `310.81M` total / `243.70M` non-embedding parameters).
- **Speed Synthesis (`KERNELS.md` Refresh 12)**:
  - `ckpt=0` (`checkpoint_loop=0`, compiled blocks at `N_loc=32,768`, `<= 50 GiB`, with `66 GiB` HBM preflight fallback to `split_ckpt=1`).
  - `SPLIT_FAR=True` (`BIAS_MODE="tile"`, verified via runtime `_probe_aten_far` self-test against reference fwd+bwd on built-in `torch.ops.aten._flash_attention_forward`/`_backward`).
  - Repaired reverse-tap `inkling_static_sconv.py` + `out.squeeze(0)` single-query `inkling_attnres.py` (`NB=7 <= 8`, `0` SM90 register spills) + zero-copy `inkling_canond_swiglu.py` + `inkling_msar12.py`, with contiguous `torch.empty` across all real & `@register_fake` custom ops (`torch.library.opcheck` verified on non-contiguous slices).
- **Architecture & Recipe Synthesis**:
  - **Boundary-Aligned `Full-32K` (`full_attn_offset=3 -> [3, 9, 15]`)**: aligns every 32K global retrieval layer with a `BlockAttnRes` boundary (`[0, 3, 6, 9, 12, 15]`), leaving 2 `SWA-1024 + CanonD-SwiGLU` synthesis coda layers (`L16, L17`).
  - **Boundary-Aligned `BoundaryLexMixV` (`[3, 6, 9, 12, 15, 17]`)**: swaps redundant `L0` to `L17`, injecting crisp `x0` value residuals into all 3 `Full-32K` layers, both midpoint SWA boundaries, and final coda layer `L17`.
  - **SM90 Zero-Copy `CanonD-SwiGLU` + `L0` 12-tap `<eos>`-isolated `MSAR-12` + `<eos>`-Smear + `SublayerScale(2.0, 0.5)`**.
  - **Training Stack**: 32K trajectory BPE + `DualSurface` + `ShardedInklingMuonH` (`emb_wd=0.02`, `fball_final_scale=1.0`) + DDP-exact `Sqrt-Repo-Balanced` `ArgsOnly-LSE0(8.0)` `head_bias` + linear WSD (`wsd_decay=0.22`, `stable_end=0.78`, `min_lr_frac=0.015`) + dual-gated `extra_stream` (`extra_min_pass=0.85`, `t in [0.56, 0.76] -> 0`) + `[0.78, 1.00]` pure-primary `PEMA(2.50)` / `Sphere-SWA` selection + `1/tau*` temperature fold (`target_train_wall=3465.0s`, `budget.json={"test_time_adaptation": false}`).
