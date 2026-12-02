# `sr-38/exp10-groupb-inkling1p-argslse0-xsa-downr-60m` — Group B `ArgsOnly-LSE0` + Zero-Param Full-Attn XSA + Paired `SublayerScale`/`down_proj`-Radius on Unlooped `18L x 1024D` Inkling 2 Mini

## Builds-on & Citations
Builds directly on `sr-38/exp09-groupb-inkling1p-extra-60m@69b1179` (holding the `18L x 1024D` 1-pass Inkling trunk, Group-D SM90 kernels, and all 7 Group-B `/data/train` + `/data/train/extra/` data fixes 100% identical) and adds three zero-overhead, 2/2-seed-verified pure-static upgrades:

1. **`ArgsOnly-LSE0` Output Prior (`head_bias_mode="learn_lse0"`, `+V = +32K` params, `0.00 ms` overhead)**:
   - Motivated by **Li et al. (2022, EMNLP Findings, `arXiv:2210.14431`, `DIGEST_01.md` §1.6)** (*Residual Learning of Neural Text Generation with n-gram Language Model*): fit the neural LM to the residual over a base distribution so trunk capacity focuses on conditional semantics rather than re-learning target token base rates.
   - Crucial discovery reconciling `sr-02` (`#d00d0d9`, falsifying all-token `HeadMarginal` on `DualSurface 1p`): initializing `head_bias` from **all-token** counts (`cat 0..7`) hurts `<tool_args>` BPB (`+0.17` worse in `exp10b`), whereas initializing strictly from **selected non-holdout `/data/train` `<tool_args>` tokens (`cat in {6,7}`)** as `log(probs)` guarantees exact `logsumexp(head_bias) == 0.0` (zero step-0 Z-loss conflict!) and cuts unseen-repo `<tool_args>` BPB by **`-0.18602` (`2/2` seeds)**.
   - Trained end-to-end inside `FusedDenseBF16CE` (`torch.addmm` + zero-copy `head_bias_grad_buf` inside `adam_flat_buf`), included in SWA/PEMA/BEMA, and folded jointly with `lm_head.weight` by `1 / tau*` at static calibration.
2. **Zero-Param Full-Attention XSA (`use_xsa_full=1`, `0` params, `<0.1%` FLOPs)**:
   - Implements Exclusive Self-Attention (**`arXiv:2603.09078`**) strictly on the 3 global Full-32K layers (`layers 5, 11, 17`), projecting out the self-value component `((y * vn).sum(-1, keepdim=True)) * vn` in exact FP32 after SDPA so global attention heads dedicate 100% of their capacity to cross-position retrieval and synthesis rather than self-echo.
3. **Paired `SublayerScale(2.0, 0.5)` + MuonH-Preserved `mlp_down_radius_scale = 1/sqrt(6)` (`+36K` params, `0.00 ms` overhead)**:
   - Bare `SublayerScale(2.0, 0.5)` was previously falsified on unlooped `18L` (`sr-67/exp07`, `+0.02430 [2/2]`) because norm-preserving `ShardedInklingMuonH` kept `down_proj` on its full Frobenius sphere. Scaling `down_proj.weight` at init by `1/sqrt(6)` (`0.40824829`) sets its permanent MuonH sphere radius and flips the pair into a **`4/4`-run (`2/2` on both Hydra and non-Hydra branches)** unseen-repo `<tool_args>` winner while shrinking `mem_gap`.
4. **Native-BF16 Scoring Logits (`_M.logits`) & Scorer Import Safety**:
   - Eliminates redundant FP32 `lm_head` casts during chunked `4096`-token scoring matmuls (`torch.addmm` / `torch.mm` directly in `h.dtype`), and verified clean under `importlib.util.spec_from_file_location` (`0` `sys.modules[__name__]` references).
5. **Flag-Gated `CanonHydraNgramMemory` (`--ngram_inject source --ngram_canon 1`, OFF by default)**:
   - Inspired by **NextTransformer Hydra (`/opt/start/refs/NextTransformer_DIGEST.md`)** and **Engram (`Cheng et al. 2026, arXiv:2601.07372`)**, hashing canonical-surface stems (`owners[1]`) into a strictly causal, `<eos>`-isolated `{2,3}`-gram depth source for `BlockAttnRes`. Canonical-surface hashing beat raw hashing on every metric (`-0.01144` args, `-0.01388 [2/2]` all, `-0.03397 [2/2]` gap) and cut `unseen_all_bpb` by `-0.084..-0.121 [2/2]`, but split `1/2` on `unseen_args_bpb` in both `K4 vs K3` and `L3 vs L2`, so it is kept OFF by default for 1-hour wall-time discipline.

## 10-Arm x 2-Seed Unseen-Repo `/data/train` Ablation (`exp10c` + `exp10d`, `0` `/data/dev` reads)
All 20 runs trained from scratch on `/data/train` (`64` steps, seeds `101, 202`) and evaluated on `24` strictly unseen `/data/train` repos (`48` repo-seed evals, `causal_diff = 0.0e+00` everywhere):

| Arm | `s101` unseen_args | `s202` unseen_args | Mean `unseen_args` | Δ vs `K0_base` | Mean `all_bpb` | Mean `mem_gap` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `K0_base` | `2.17663` | `2.18690` | `2.18176` | `+0.00000` | `2.14069` | `-0.19920` | Anchor |
| `K1_fixed_lse0` | `1.97954` | `2.02731` | `2.00343` | `-0.17834 [2/2]` | `2.26901` | `+0.06829` | 2/2 (`46/48` repos) |
| `K2_learn_lse0` | `1.96635` | `2.02514` | `1.99575` | `-0.18602 [2/2]` | `2.26082` | `+0.07255` | 2/2 beats `K1` (`-0.00768`) |
| `K3_fixed_xsa` | `1.96257` | `2.01632` | `1.98945` | `-0.19232 [2/2]` | `2.25721` | `+0.05192` | 2/2 beats `K1` (`-0.01398`, `47/48` repos, gap `-0.01637`) |
| `K4_canon_hydra` | `1.94314` | `2.03997` | `1.99155` | `-0.19021 [2/2]` | `2.17301` | `+0.03081` | 1/2 vs `K3`; `-0.08420 [2/2]` all_bpb |
| `K5_raw_hydra` | `1.97688` | `2.02911` | `2.00300` | `-0.17877 [2/2]` | `2.18689` | `+0.06479` | Loses to `K4` on args/all/gap |
| `K6_combo_syn` | `1.93827` | `2.03176` | `1.98501` | `-0.19675 [2/2]` | `2.19100` | `+0.08713` | 2/2 beats `K4` (`-0.00654`) |
| `L1_learn_xsa` | `1.95479` | `2.02544` | `1.99012` | `-0.19165 [2/2]` | `2.26046` | `+0.05761` | 2/2 smaller gap vs `K2` (`-0.01494`) |
| **`L2_learn_xsa_syn`** *(default)* | **`1.95403`** | **`2.02194`** | **`1.98799`** | **`-0.19378 [2/2]`** | `2.30537` | **`+0.04634`** | **Selected: 2/2 beats `L1`, lowest non-Hydra gap, 0% overhead** |
| `L3_learn_xsa_chydra_syn` | `1.94809` | `2.02893` | `1.98851` | `-0.19325 [2/2]` | `2.18480` | `+0.07702` | 1/2 vs `L2` (`-0.12057 [2/2]` all_bpb); flag-gated OFF |
