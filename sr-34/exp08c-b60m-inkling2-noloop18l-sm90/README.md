# `[B][60m]` `sr-34/exp08c-b60m-inkling2-noloop18l-sm90`

## Hypothesis & Controlled Design
Per the `2026-12-02 13:30 / 14:30 / 15:40 UTC` owner directives (`L1` unlooped Inkling 2 Mini beats `L3` looped by `-0.042` BPB in 1h: `0.1529` @ `3,815` steps vs `0.1946` @ `1,593` steps), this run pairs **18-layer unlooped Inkling 2 Mini** (`loop_num_passes=1`, `L=18, D=1024, M=3,072, H=16, KV=4, hd=64`, `308.78M` params; preserving native `5:1` `SWA-1024 : Full-32K`, 4-tap K/V short conv, 1,024-tap input-conditioned relative-lag bias, and 3-layer `BlockAttnRes`) against bare `18L` `sr-70/ink18-noloop-60m` (`9e4324bd`, owner trainer without Group B stack) and `12L x 3-pass` `sr-26/exp09`:

1. **Trunk (`18L x 1-pass` Inkling 2 Mini + `indep_head=1` + `SublayerScale(2.0, 0.5)`)**:
   - Eliminates `3x` loop replay (`checkpoint_loop=0`, zero `MessageGate` projections, `18` forward visits vs `42` in `12L x 3-pass`) while adding `+6` dedicated physical layers (`3` full `5:1` cycles, `Full-32K` retrieval at `L5, L11, L17`).
   - Adds per-channel 1D `post_attn_scale` (`init=2.0`) and `post_mlp_scale` (`init=0.5`) (`+36,864` params = `+0.0119%`, `sr-50@443b27a2`) to break the `29.8x` MLP-over-Attention output variance lock induced by Frobenius-sphere `ShardedInklingMuonH`.
2. **Group B Data, Regularization & Post-Extra Cooldown Spherical Averaging**:
   - Runtime dataset-agnostic `auto_discover_subsets` `/data/train/extra` mixture (`t_frac in [0.25, 0.76]`, `p_max=0.30`, annealed strictly to `0.0` before `0.76` so cooldown is 100% target distribution) + `sr37` quality-weighted sampler (`res0_rel=0.06, dup_rel=0.35, repo_alpha=0.30`).
   - Runtime recurring `system_bodies` macro tokenization + `32,768` BPE + `DualSurface` lexical embedding/head sharing + `MTP` auxiliary head (`0.08`).
   - `emb_wd=0.04`, `head_drop=0.03` annealed to `0` at `t_frac=0.82`, `z_loss=0.0`.
   - **Post-Extra Cooldown-Anchored Spherical Power-EMA & Sphere-SWA**: `ema_start=0.77, ema_every=4, power_ema_gamma=2.50` (exact finite-sample polynomial weights `w_m = m^2.50` over pure-train cooldown snapshots) + `swa_start=0.80, swa_late_start=0.88, swa_every=6`, selecting on held-out train `val_probe_docs=48` across 13 candidates including Frobenius-sphere-restored `ema_slow_sph`, `ema_slow_sph075`, `swa_sph`, `swa_late_sph`, and `blend_swa_ema_sph` (plus bugfix in `optim_zero1.py::update_swa` routing late-SWA Adam updates to `self.swa_late_adam` instead of `self.swa_adam`).
3. **Group D Verified SM90 Kernels & Zero Mid-Run Eval Overhead**:
   - `sr-71` `inkling_attnres.py` + `inkling_sconv.py`, `sr-54` `inkling_static_sconv.py`, `sr-72` `inkling_attn_fused.py` (`BM=32` bwd), and `smem_ce=1`.
   - `--eval_curve 0`, `--post_reserve_s 22.0`, `--target_train_wall 3495.0` (`budget.json = {"test_time_adaptation": false}`).

## Pre-Submission Verification
- `SublayerScale(2.0, 0.5)` `no_ckpt == std_ckpt == split_ckpt` parity: `max_h_diff = 0.000e+00`, `max_g_pa = 0.000e+00`, `max_g_pm = 0.000e+00`.
- All 13 SWA / Spherical Power-EMA candidates + `restore_final_to_model()`: `max_restore_err = 0.000e+00`.
- 2-rank DDP end-to-end `train.py` + `nanotb.score`: `offsets_check=True`, `roundtrip_check=True`, `causal_check=True (max_diff=0.0)`, `stateless_check=True (max_diff=0.0)`.
- Submission archive SHA256: `3817076c76054f259c8dbf7dbb0ab59d5a53c120351a9bedbf1e9566e4d680af` (`100.0 KiB`, `0` banned copy/pointer/TTA regex hits).
