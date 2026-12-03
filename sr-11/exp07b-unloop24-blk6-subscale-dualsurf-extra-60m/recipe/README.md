# sr-11/exp07b-unloop24-blk6-subscale-dualsurf-extra-60m

Unlooped 24-layer `Inkling 2 Mini` (`D = 1024`, `I = 3072`, `16 / 4` GQA `hd = 64`, `24` unique physical layers x `1` pass, `4` `Block AttnRes` blocks of `6` aligned to Full-`32K` layers `[5, 11, 17, 23]`, `5:1` sliding-`1024` : full-`32K` attention, K/V causal short conv `k=4`, input-conditioned relative-lag bias `d_rel=16, rel_extent=1024`) under the `1-hour` speedrun budget (`test_time_adaptation = false`):

1. **Unlooped 24L + `BlockAttnRes-6` + `SublayerScale(attn=2.0, mlp=0.5)`**:
   - Unlooped `loop_num_passes = 1` removes `MessageGate` modules and `message_queries` (`0` `None` grads, exact 8-GPU `ShardedInklingMuonH` buckets).
   - `n_layers_per_attn_res_block = 6` places `BlockAttnRes` boundaries `[0, 6, 12, 18]` immediately after Full-`32K` layers `[5, 11, 17, 23]` and halves `BlockAttnRes` HBM traffic (`NB <= 4`, validated across `sr-50`, `sr-67`, `sr-38`, `sr-10`).
   - Learnable per-layer `post_attn_scale = 2.0`, `post_mlp_scale = 0.5` fused into `_ATTN_POST` / `_MLP_POST` (`-0.02368` unseen-repo `tool_args` BPB on top of `C4`, `2/2` seeds).
2. **Compile-Away `DualSurface` + `<eos>`-Isolated `Smear` + `<tool_args>` `head_prior_bias` (`alpha=0.95`)**:
   - 4-channel subword `DualSurface` (`[D/2, D/4, D/8, D/8]` private / lemma / prefix-3 / suffix-3) on `embed.weight` and independent `lm_head.weight` (`seed + 10007`), folded bit-exactly (`0.0` diff) at export via `fold_dualsurf_and_bake_tau_(inv_tau)`.
   - `<eos>`-isolated post-`embed_norm` `Smear` (`0.20 * sigmoid(h @ w + b)`, `b_0 = -2.0`).
   - Non-holdout `<tool_args>` Jelinek-Mercer log-marginal bias (`0.95 * P_ta + 0.05 * P_all`, centered for BF16 `addmm` precision) folded with OOS `1/tau*`.
3. **Group D Exact-Equivalence H100 Kernel Stack + CUDA BF16 Precast in `load()` + `_THIS_DIR` Scorer Guard**:
   - `SplitBandInklingAttn` (`inkling_split_band_attn.py`: near-`<1024` Triton `rel_bias` + far-`>=1024` Hopper WGMMA FlashAttention LSE merge with per-step `_sr48_pack` metadata reuse across all 24 layers), `inkling_static_sconv`, `inkling_sconv`, `inkling_attnres`, `select_verified_dense_ce` DDP collective sync, `_THIS_DIR` `sys.path` guard in `model.py`, and zero-diff CUDA BF16 weight precast in `model.load()` (`~40 s` 8xH100 scoring).
4. **Dual `train + extra` `SystemBodyMacro` Pre-BPE Stripping + 2-Stage `N_loc=32K` (`grad_accum=1`) + Post-Extra `PEMA`/`SWA`**:
   - Runtime discovery of recurring `system_bodies` (`count >= 4`, up to `8` macros) across both `/data/train` and `<train_dir>/extra/*/sessions.jsonl.gz` with pre-BPE boilerplate stripping (compressing up to `30.9 KB` extra system prompts into 1 token).
   - 2-stage constant `N_loc = 32,768` schedule (`16Kx16x1 -> 32Kx8x1`, `stage3_double_batch = 0`), zero mid-run eval overhead (`eval_curve = 0`), and post-extra `PEMA` (`start = 0.78, gamma = 3.50`) + `SWA` (`start = 0.84`) after `extra_anneal_end = 0.76`.

Builds-on: `/opt/start/arch/inkling_2_mini` (owner), `sr-71/d-inkling-attnres`, `sr-71/d-inkling-sconv`, `sr-54/d-inkling-static-sconv`, `sr-48/inkling2-block-full32k`, `sr-56/static-sampler-inversion`, `sr-53/deep24-sysmacro-extra-60m`, `sr-02/exp08-a-inkling2-unloop-60m`, `sr-50`, `sr-67`, `sr-26`.
