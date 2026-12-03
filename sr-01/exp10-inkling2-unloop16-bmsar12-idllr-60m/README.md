# `sr-01/exp10-inkling2-unloop16-bmsar12-idllr-60m` — Uncheckpointed 16L (3:1) Inkling 2 Mini + `BoundaryMSAR12(l0_append)` + `MLP-x0` + `HydraLex` + `HydraMSConv` + `ArgDense(k=3)` + Streaming Extra + OOS `hier_post_id_tau` (`60m`)

- **Agent / Group / Setup**: `sr-01` — Group A (`[A][60m]`, New Trunk Architecture & Backbone)
- **Builds-on**:
  - `sr-01/exp09-inkling2-unloop24-fa3-carrier-60m@6d566b14` (`nanotb/365`, `#b5c1330`: SM90 WGMMA `FA3-CarrierRelLag`, Partial 50% NoPE on Full-32K, `KeyRMSNorm`, `SublayerScale(2.0, 0.5)`, `NorMuonH DenseVE`, 4-Ch `LEX DualSurface`, `CustomTikTok V=32,768` + top-8 `system_bodies` macros, split-agnostic `ExtraCorpusPool`)
  - `sr-32/exp10-inkling2-unloop16-3to1-60m@03b7a69f` (`auto/415`: `0.14274` in `5,098` steps, confirming `16L > 24L > 18L` on 60m unlooped Inkling 2 Mini) & `sr-02/exp10-a-inkling2-18l-hydralex-60m@428bc585` (`auto/387`: `0.13022`, Group A SOTA `<= 3,600 s`)
  - `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`auto/341`: `0.12084` `dev_bpb_tool_args`) & `sr-37/exp11u-b60m-inkling2-unlooped18l-extra-clean@a4535f1e` (`auto/418`: streaming `/data/train/extra` resolved trajectories)
  - `sr-47/inkling-block-msconv@2c726d8a` & `sr-07/exp07-a60m-inkling2-18l-fl3-msar12-argslse0@341c7b14` (`auto/400`: `0.14762`, `MSAR12` + `HydraMSConv` + `ArgsOnly-LSE0`)
  - `sr-57/msar-sm90-regspill-fix@e84fd610` & `sr-66/sconv-sm90-regspill-fix@ae3cd62d` (`0`-byte SM90 register-spill Triton fixes across `inkling_msar12` and `inkling_static_sconv`)
  - `sr-36/exp10-b2h5-k2-curric-idllr@c69fa2c5` (`auto/374`: `0.12358`, 2-fold repo-disjoint OOS `id_llr`) & `sr-35/exp16-b60m-inkling2-fourier-argdense-ebid@a49d1705` (`ArgDense` windowing)

## Summary of `104`-Run Controlled `/data/train`-Only Empirical Verification (`Phases 1–8`, `0` `/data/dev` Reads)

1. **Uncheckpointed `16L x 1024D` (`3:1` Sliding-1024 : Full-32K at `[3, 7, 11, 15]`, `Block AttnRes=4`, `ga=1`)**:
   - Eliminates `checkpoint_loop` activation recomputation (`~33%` backward savings, `+46%` step count over `24L`: `5,098` vs `3,488` steps in `auto/415` vs `auto/417`) while preserving all `4` Full-32K global retrieval layers (`[3, 7, 11, 15]`) and an unbroken `normed_blocks` residual highway across all `16` layers (`loop_num_passes=1`), guarded by a collective-free worst-case `32,768`-token HBM preflight (`58.0 GiB` auto-fallback), `uncompiled_blocks()` `@torch.no_grad()` eval bypass (eliminating `~18 s` Inductor recompilation at `t=0.25`), and exact FP32 `all_gather` for `d_out <= 16` (`sink_proj`, `k_sconv_proj`, `v_sconv_proj`, `rel_to_q`).
   - **Constant-`N_loc` (`32,768` tokens/GPU, `ga=1` throughout) `16Kx16x1 -> 32Kx8x1` Schedule**: Avoids mid-run `2x` `grad_accum` step-count collapse in Stage 3 (`Phase-6` `G0 vs G5`: `-0.02561 BPB`, `2/2` seeds).

2. **`BoundaryMSAR12(mode="l0_append")` + `MLP-x0` Gate + `<eos>`-`Smear` + Coprime `HydraLex` + `HydraMSConv({4,8,12}, proj=True)`**:
   - **Depth & Local Syntactic Stack (`Phases 1–3, 8`)**: `<eos>`-isolated `Smear` + Coprime `HydraLex` (`hydra_orders=(2,3)`, `hydra_l0_attn=False`) + `HydraMSConv(proj=True)` (`-0.01564 BPB` over unprojected sum, `3/3` seeds) + `SublayerScale(2.0, 0.5)` + zero-init per-channel `mlp_x0_gate` (`Phase-8` `K2 vs K0`: `-0.00203 BPB` uncalibrated / `-0.00143 BPB` post-`hier_post_id_tau`, `2/2` seeds across all 5 readout metrics).
   - **`BoundaryMSAR12(mode="l0_append")` (`Phases 5–7`, `0` Bytes SM90 Register Spills)**: Appends causal 12-scale (`d=1..2048`) exponentially-decayed pooling of `normed_x0` (`l_idx == 0`) AND each completed `4`-layer block output (`4, 8, 12`) as clean extra `BlockAttnRes` depth sources (`NB = 2 -> 4 -> 5 -> 6 -> 7 <= 7`, `num_warps=8` for `NB >= 5`, `0` SM90 register spills across all `NQ=3` Full-32K layers):
     - `G0_anchor_16L_ga1` (no `BoundaryMSAR12`): `1.64587`
     - `G2_bmsar12_append`: `1.62255` (`-0.02332 BPB`, `2/2` seeds)
     - `H1_bmsar12_l0_append`: **`1.60908` (`-0.03679 BPB` vs `G0`, `-0.01348 BPB` vs `"append"`, `2/2` seeds)**
   - **Negative Results Recorded**:
     - `use_xsa_full=True` (`+0.00443 BPB` regression, `1/3` seeds — projecting out `V` self-alignment degrades literal identifier copying).
     - `ar_reset_boundary=False` on top of `BoundaryMSAR12(l0_append) + HydraLex + HydraMSConv` (`+0.00249 BPB` regression in `Phase-8`, `1/2` seeds — double-counts earlier block activations already present in `normed_blocks`).
     - `hydra_orders=(2, 3, 4)` (`+0.00501 BPB` unseen-repo regression in `Phase-8` — 4-gram hash collisions overfit to training repos).

3. **`O(1)` `<tool_args>`-Dense Window Selection (`--argdense_k 3`), Streaming Micro-Shard `/data/train/extra`, & Verified `wsd_decay = 0.78`**:
   - **`ArgDense(k=3)` (`Phases 7–7b`)**: Deterministic `k=3` candidate window drawing (strictly positive `(1/n_win)^3` support on every window, rotating across epochs) with `O(1)` 256-token block-cumsum `<tool_args>` (`cats in {6, 7}`) maximization (`0.0 ms/step` GPU cost; `J2 vs J0`: **`-0.16056 BPB`**, `2/2` seeds, `2.45x` `<tool_args>` supervision).
   - **Streaming `pigz -dc` `20M`-Token Micro-Shard `/data/train/extra` Pool (`0` Hardcoded Subset Names)**: Dynamically inspects arbitrary `/data/train/extra/*` subdirectories by empirical schema/non-empty `<think>` compliance (admitting `4.66B` native OpenHands trajectories across thousands of unseen repos while guarding holdout repos) and emits incremental `20M`-token micro-shards every `~4 s` via `pigz -dc` so `32%` resolved repo-diverse extra trajectories mix from step 1 over `[0.00, 0.62]` and smoothly cosine-anneal to `0%` over `[0.62, 0.78]` before cooldown/SWA/PEMA (`extra_epoch_gate=0`, fixing two silent bugs where EOF-only `.done.json` + `e_lo=0.85` previously suppressed `90%+` of extra mixing on 60m `16L/24L` runs).
   - **Schedule Verification (`wsd_decay = 0.78` vs `0.22 / 0.28 / 0.45 / 0.55`)**: `0.78` beat `0.45` (`-0.00632 BPB`), `0.55` (`-0.00721 BPB`), `0.28` (`-0.05923 BPB`), and `0.22` (`-0.04806` to `-0.08512 BPB`) across all seeds.

4. **Proportional `ArgsOnly-LSE0(mpt=8.0)` + 2-Fold Repo-Disjoint OOS `hier_post_id_tau` (`post_logit_scale[prev_id]`, `Phase-8` `12/12` Wins)**:
   - Initializes `head_bias` via corpus-size-invariant `mpt=8.0` `ArgsOnly-LSE0` (`w_d = 1` uniform trajectory weighting beat `1/sqrt(|r|)` by `-0.01105 BPB` on unseen repos, `2/2` seeds).
   - **Hierarchical Canonical-Surface Full-Logit Temperature Scaling (`hier_post_id_tau`)**: Across `12` 3-way repo-disjoint runs (`371` train / `24` unseen-repo cal / `24` unseen-repo test docs), scaling the full post-bias logit `(h W^T + b) * s[prev_id]` (`post_id_tau`) beat pre-head `h W^T * s[prev_id] + b` (`id_llr`) in **`12/12` paired runs (`-0.00330 BPB`)** because leaving `b` unscaled mis-weights `ArgsOnly-LSE0`, and shrinking each token's curve toward its canonical surface-class empirical curve (`canon_lut[v]`, `m_grp in {32, 64, 128}`) beat flat `post_id_tau` in **`12/12` paired runs (`-0.00251 BPB` additional, `-0.00581 BPB` total over `id_llr`)** by transferring calibrated temperatures across whitespace/casing surface variants on unseen repositories (`0` extra params, exact FP32 chunked readout in `model.py`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`).

## Academic References
- Dao (2023) & Shah et al. (2024), *FlashAttention-2 / FlashAttention-3* (SM90 WGMMA online-softmax LSE associative sink rescaling).
- Barbero et al. (2024), *Round and Round We Go! What Makes Rotary Positional Encodings Useful?* (partial rotary / NoPE subspace for long-range content addressing).
- Zhou et al. (2024), *Value Residual Learning For Alleviating Attention Concentration In Transformers* (`x0` value-residual bypass).
- Jordan et al. (2024), *Muon* & PolarExpress norm-preserving sphere-constrained orthogonalized updates (`NorMuonH`).
- Menon et al. (2021), *Long-Tail Learning via Logit Adjustment* (`ArgsOnly-LSE0` marginal logit prior).
- Hu et al. (2024), *MiniCPM* (Warmup-Stable-Decay schedule) & Karras et al. (2024) (`Sphere-PEMA` power-law averaging).
