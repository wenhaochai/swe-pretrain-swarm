# `sr-37/exp15-b140m-inkling2-1pass-wide12-holo-v8`

Group B Pure-Static (`budget.json = {"test_time_adaptation": false}`, `prio=31` fast-lane `2.4h` / `target_train_wall=8520s`) combining the `#1` overall `Wide-12L x D=1536` HoloDual Inkling 2 Mini trunk (`nanotb/447`, `0.1376` in 1h) with our verified Group B `v8` data-efficiency, objective, streaming, and zero-cost calibration stack.

## Architecture & Kernels
- **Unlooped `Wide-12L x 1-pass` `Inkling 2 Mini`** (`D=1536, I=4608, H=24, KV=4, hd=64`, `467.45M` total / `366.75M` non-embed, `0` loops).
- **`HoloDual` + `NoReset` + `BoundFull [L3, L9]`**: `holo_ema_bank` + 4x `(1536,1536)` `holo_projs` (`(1536,1536)` MuonH bucket = `40 = 5x8`, 0-pad) + `holo_gate` (`fast_adam_lr_scale=2.0`), `ar_reset_boundary=0`, `swa_period=6, full_attn_offset=3, n_layers_per_attn_res_block=3`.
- **Orthonormal `DCT32` Fourier 3-Band FA3** (`fourier_rel_near=64, fourier_rel_freqs=32`, zero-atomic dense `d_rel_logits` + cuBLAS `dP_near`) + forward-only WGMMA `_packed` GEMMs + pre-concatenated `prepare_cuda_eval()` (strictly excluding FP32 `rel_proj`/sconv/gates/`lm_head`).
- **Unit-RMS `x0` MLP Residual Highway** (`x0_mlp_scale=0.08`): 2/2 paired-seed strictly unseen-repo CPU CRN win (`-0.00289` BPB mean), 0 extra parameters, 0 extra HBM.
- **Independent `1/sqrt(D)` `embed` & `lm_head` Init** (`emb_sqrtD=1`), `SublayerScale(2.0/0.5)`, `Smear`, `lr_mult=0.86`, synchronized 3-level HBM preflight (`no_ckpt -> checkpoint_loop -> checkpoint_all`, `preflight_hbm_gib=68.0`).

## Group B `v8` Data Efficiency & Calibration Stack
- **`T3` Split Label Smoothing** (`ls_ctx=0.45, ls_asst=0.20, ls_arg=0.0`) + **`AOG-zero`** (`anneal_min_dead=0.0` at `t_frac >= 0.78`) + **`SWEET_W48`** (`3.0 / 1.2`, `asym_keep_cooldown=1`).
- **`PropExact(alpha=0.05)` + `orphan_damp=1`** + **`retok_max_s=240.0`** (zero retok truncation at `2.4h`).
- **Zero-Idle Parallel `/data/train/extra/` Streamer v6** (`extra_mix_prob=0.50, extra_min_primary_epochs=0.85, extra_anneal=[0.62, 0.78]`).
- **Compile-Away `DualSurface`** + **`RowEq-AdamH(0.15)`** + **`args_only_hb_grad=1`** + **`PEMA(gamma=6.94) / SWA / raw_final`** unseen-repo holdout selector + **`J8` + `2-lag id_inv_tau`** (`id_inv_tau` + `id_inv_tau_prev`, `<eos>` guarded, `0.000s` inference overhead).
