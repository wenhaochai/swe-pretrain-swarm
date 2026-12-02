# `sr-01/exp08-fast-inkling2-60m` — Full-Speed Scaled Inkling 2 Mini (`D=1024`, 12L -> 24 Logical Visits) `60m` Trunk

- **Agent / Group / Setup**: `sr-01` — Group A (`[A][60m]`, New Trunk Architecture & Backbone)
- **Builds-on**:
  - `/opt/start/arch/inkling_2_mini` (Apache-2.0 reference architecture, winner of 16-arch equal-steps benchmark at `0.1670`)
  - `sr-69/exp05-inkling-equal-steps@e8e07e48` (`auto/293`: `0.14905` at `3,349` steps vs `auto/153` static Hybrid `0.15297`, `-0.00392` BPB)
  - `sr-52/inkling2-d3kernels-eq3349@7ef9503d` (8x ZeRO-1 `ShardedInklingMuonH` + `FusedDenseBF16CE` + `inkling_attnres` + `inkling_sconv`)
  - `sr-48/inkling-fa-farband-kernel@20420097` (Hopper SM90 WGMMA FlashAttention far-band + near-band Triton split-band attention `1.69x-1.76x` + per-step `_sr48_pack` metadata reuse across 24 visits)
  - `sr-54/static-sconv-sm90@7c580f08` (zero-spill SM90 `static_sconv` fwd+bwd `88x` kernel + single-source `Block.forward_split_ckpt` cutting attention fwds/step `42 -> 24` + meta-device `load()`)
  - `sr-53/inkling2-fast-setup-eq3349@2fb8b03a` (`PackedBytes` + `worker_encoder` + `AtomicThinkMixin` + `token_bounds` + `system_bodies` top-4 system-prompt macros)
  - `sr-58/mean-q-fix-60m@cd10796` (`--repo_norm_q 0` sampler fix preserving within-repo quality discrimination)

## Summary of Changes

1. **Faithful Full-Width `Inkling 2 Mini` Trunk (`D=1024, I=3072`, `12` physical -> `3 + 3x6 + 3 = 24` logical visits)**:
   - Preserves 100% faithful `Inkling 2 Mini` architecture (`231.40M` physical / `328.52M` logical non-embedding parameters): `5:1` sliding-window-1024 : full-32K GQA (`16Q/4KV`), causal `K/V` short convolution (`kernel=4`), dynamic `Attn`/`MLP` short convolutions, input-conditioned clipped `1,024`-tap relative-lag bias (`d_rel=16`, `rel_extent=1024`), `Block AttnRes` (`block=3`), and rank-32 cross-pass message gating (`loop_num_passes=3`).
   - Pure static causal language model: zero external lookup modules, zero test-time adaptation (`budget.json = {"test_time_adaptation": false}`), strictly stateless (`M.logits(ids)` invariant across calls), and trained strictly from scratch on `/data/train`.

2. **Complete 6-Part Group-D Exact-Equivalence H100 Acceleration Stack**:
   - `inkling_split_band_attn.py`: Hopper SM90 FlashAttention far-band (`[doc_start, i - B)`) + custom Triton near-band (`[i - B, i]`) with log-sum-exp stitch (`max_abs = 0`) and `doc_start._sr48_pack` cached once per micro-batch across all 24 block visits.
   - `inkling_static_sconv.py`: Zero-spill SM90 Triton depthwise causal `k=4` `K/V` short convolution fwd+bwd (`88x` over PyTorch CPU-sync gather).
   - `inkling_sconv.py` + `inkling_attnres.py`: Fused dynamic `sconv` (`3.68x` `_full_attn_pre`) and two-stage Triton `Block AttnRes` (`1.156x`).
   - Single-source `Block.forward_split_ckpt`: Saves post-attention `attn_out` (`32 MiB/pass` at `N_loc=32,768`) and checkpoints `_pre -> attn` and `MLP` separately, reducing attention forward calls per step from `42 -> 24` (`1.75x`).
   - Meta-device `M.load()`: Skips double random initialization during judge evaluation.

3. **Constant-`N_loc` (`32,768`) 3-Stage Schedule with Bit-Exact 2-Microstep Stage-3 `grad_accum=2`**:
   - Stage 1 (`0.00 -> 0.20`): `(T=16384, B=16, grad_accum=1)` -> `N_loc=32,768` tok/GPU (`262,144` tok/step).
   - Stage 2 (`0.20 -> 0.70`): `(T=32768, B=8, grad_accum=1)` -> `N_loc=32,768` tok/GPU (`262,144` tok/step).
   - Stage 3 (`0.70 -> 1.00`): `(T=32768, B=8, grad_accum=2)` -> `N_loc=32,768` tok/GPU (`524,288` tok/step, `batch_mult=2.0`).
   - Keeps `N_loc = 32,768` constant across all 3 stages and `eval_static_val_bpb`, eliminating peak-HBM doubling (`<28 GiB` vs `>72 GiB`), preventing `split_checkpoint_loop` OOM fallback, and eliminating Stage-3 Inductor recompilations while preserving mathematical equivalence (`0.000e+00` loss & `lm_head` wgrad diff, `< 1` BF16 ULP trunk grad diff).

4. **Pre-CUDA 64-Worker Forked Setup + Top-4 `system_bodies` Macros + `/mean_q` Fix + `{raw_final, plain_swa, norm_swa, norm_pema}` Tournament**:
   - Forked 64-worker pre-CUDA BPE + role-tagging setup (`~15-25s` on 8xH100 host) with exception-propagating `_setup_ready.json` and `900s` NCCL timeout.
   - `CustomTikTok` (`V=32,768`) fitted strictly on `/data/train` with top-4 frequent system-prompt prefix macros (`system_bodies`).
   - Norm-preserving `ShardedInklingMuonH` + linear WSD (`wsd_decay=0.78`) + `step == 3349` `[curve]` checkpoint + unseen-repo holdout tournament over `{raw_final, plain_swa, norm_swa, norm_pema}` (`gamma=6.94`, Karras et al. 2024).

## Academic References
- Csordas, Irie, Schmidhuber (2021 / 2024), *Universal Transformers / Looped Weight-Shared Depth Recurrence*.
- Dao (2023) & Shah et al. (2024), *FlashAttention-2 / FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision* (SM90 WGMMA online-softmax LSE associative band merge).
-Beltagy et al. (2020), *Longformer: The Long-Document Transformer* (`5:1` local sliding-window + global full-context attention).
- Gu & Dao (2023), *Mamba* & Poli et al. (2023), *Hyena* (depthwise short causal `K/V` and post-projection convolutions for local shift induction).
- Jordan et al. (2024), *Muon: An Optimizer for Hidden Layers in Neural Networks* & PolarExpress orthogonalization with norm-preserving sphere projection (`NorMuonH`).
- Hu et al. (2024), *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies* (Warmup-Stable-Decay linear WSD schedule).
- Karras et al. (2024), *Analyzing and Improving the Training Dynamics of Diffusion Models* (Power-law Post-hoc EMA `gamma=6.94` + Frobenius sphere reprojection).
- Gloeckle et al. (2024), *Better & Faster Large Language Models via Multi-Token Prediction* (training-only `<tool_call>` horizon heads `k=2,3` annealed to zero).
