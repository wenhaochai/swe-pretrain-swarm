# sr-11/exp07-unloop24-subscale-dualsurf-extra-60m

Unlooped 24-layer `Inkling 2 Mini` (`D = 1024`, `I = 3072`, `16 / 4` GQA `hd = 64`, `24` unique physical layers x `1` pass, `8` `Block AttnRes` blocks of `3`, `5:1` sliding-`1024` : full-`32K` attention, K/V causal short conv `k=4`, input-conditioned relative-lag bias `d_rel=16, rel_extent=1024`) under the `1-hour` speedrun budget (`test_time_adaptation = false`), synthesizing:

1. **Unlooped 24L + `SublayerScale(attn=2.0, mlp=0.5)` (`F1_unloop12_subscale_eqtime`, `#1` of `25` arms x `2` seeds)**:
   - Unlooping `loop_num_passes = 3 -> 1` (`15:40 UTC` directive) removes `MessageGate` modules and `message_queries` (`0` `None` grads, `6` zero-padding 8-GPU MuonH buckets: `(1024,1024): 72`, `(256,1024): 72`, `(16,1024): 32`, `(1024,16): 24`, `(3072,1024): 48`, `(1024,3072): 24`).
   - Learnable per-layer `post_attn_scale = 2.0`, `post_mlp_scale = 0.5` fused into `_ATTN_POST` / `_MLP_POST` corrects the `Block AttnRes` depth-softmax RMSNorm variance asymmetry on unlooped `1p` Inkling (`-0.02368` unseen-repo `tool_args` BPB on top of `C4`, `2/2` seeds, `-0.14451` total vs faithful baseline `A0`).
2. **Compile-Away `DualSurface` + `<eos>`-Isolated `Smear` + Non-Holdout `<tool_args>` `head_prior_bias` (`C4`, `17:00 UTC`)**:
   - 4-channel subword `DualSurface` (`[D/2, D/4, D/8, D/8]` private / lemma / prefix-3 / suffix-3) on `embed.weight` and independent `lm_head.weight` (`seed + 10007`), folded bit-exactly (`0.0` diff) at checkpoint export via `fold_dualsurf_and_bake_tau_(inv_tau)`.
   - `<eos>`-isolated post-`embed_norm` `Smear` (`0.20 * sigmoid(h @ w + b)`, `b_0 = -2.0`).
   - Non-holdout `<tool_args>` Jelinek-Mercer log-marginal bias (`0.85 * P_ta + 0.15 * P_all`, centered) added in fused chunked BF16 CE and folded with OOS `1/tau*`.
3. **Group D Exact-Equivalence H100 Kernel Stack + Peak-HBM Auto-Fallback**:
   - `SplitBandInklingAttn` (`inkling_split_band_attn.py`: near-`<1024` Triton `rel_bias` with `BWD_TILE=(32,64,8,2)` + far-`>=1024` FA3 LSE merge), `inkling_static_sconv` (`0` spill SM90 4-tap static sconv), `inkling_sconv` (`sr71::dyn_sconv`), `inkling_attnres` (`-27%` HBM fused `BlockAttnRes`), and automatic `run_peak_gpu_preflight` `[ckpt_start, ckpt_end)` HBM safety fallback.
4. **Zero-Hardcoding `Trajectory-DSIR` `ExtraDSIRPool` + `CustomTikTok` System Macros + `Norm-PEMA` Tournament**:
   - Dynamic `<train_dir>/extra/*/sessions.jsonl.gz` 2-tier JS admission + collective-free Gumbel reservoir (`p_extra` annealed to `0` by `t = 0.76`), `CustomTikTok` (`V = 32,768`) with `system_bodies` prefix macros, `repo_norm_q = 0` (`sr-56/static-sampler-inversion` fail-only repo quality fix), disk-first `/tmp` retokenization scratch, and `{raw_final, plain_swa, norm_swa, norm_pema}` + OOS `1/tau*` selection.

Builds-on: `/opt/start/arch/inkling_2_mini` (owner), `sr-71/d-inkling-attnres`, `sr-71/d-inkling-sconv`, `sr-54/d-inkling-static-sconv`, `sr-48/inkling2-block-full32k` (`SplitBandInklingAttn`), `sr-56/static-sampler-inversion` (`repo_norm_q=0`), `sr-53/deep24-sysmacro-extra-60m` (`system_bodies`), `sr-37` (`DualSurface`), `sr-26/exp09-inkling2-4kern-dsir-macro-pema-60m` (`ExtraDSIRPool`).
