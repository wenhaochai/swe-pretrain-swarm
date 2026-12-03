# `[B][60m]` `sr-26/exp11-inkling2-18l-lse0-blex-argdense-60m`

## Hypothesis & Controlled Design (`#d347a2a`)

Builds directly on `#1` faithful `1h` Inkling `nanotb/381` (`sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`, **`0.14805`**, `4,794` steps, `3,572.9 s`, `18L x 1-pass`, `full_attn_offset=3`, `SplitBand-FA3`, `SublayerScale(2.0, 0.5)`, `<eos>`-isolated `SmearGate`, `stage3_double_batch=0`), targeting the two exact bottlenecks surfaced in `nanotb/381`'s unseen-repo post-mortem (`syn = 0.53856` vs `cpy = 0.06847`) plus the Group B v2.5 data-selection and multi-epoch `extra/` gate:

1. **Non-Holdout Sqrt-Repo-Balanced `ArgsOnly-LSE0(mpt=4.0, eps=0.20)` Persistent `head_bias` (`#0c5d9ed`, Menon et al. 2021)**:
   - Computes zero-`logsumexp` unigram log-odds strictly over non-holdout `<tool_args>` targets (`cat in {6, 7}`) with `1 / sqrt(repo_arg_mass)` repo-level inverse-square-root dampening and proportional smoothing `mpt = 4.0` (`eps = 1 / (mpt + 1) = 0.20`), preventing mega-repos and frequent tokens from over-sharpening unseen-repo priors (`mpt = 4.0` beat `mpt = 8.0` by `-0.05966` BPB `3/3` seeds and `mpt = 0.0` by `-0.01684` BPB).
   - Passed directly into the fused SM90 pure-BF16 chunked CE kernel, unseen-repo validation, and post-training `1/tau*` fold.
2. **Pre-Smear `BoundaryLexMixV` (`blex_mode = "full_and_exit"`, `[L2, L3, L5, L8, L9, L11, L14, L15, L17]`, `#92f7a78`, Zhou et al. 2024)**:
   - Injects low-rank token-gated un-smeared lexical embedding `x0_lex` (`gate_dim = 32`, `bias_init = -1.5`, zero-init `blex_v_proj` at `t = 0`) into attention `V` on both the three `Full-32K` global retrieval layers (`L3, L9, L15`) and the six `BlockAttnRes` block-exit layers (`L2, L5, L8, L11, L14, L17`), preserving exact un-smeared BPE token identity across depth.
3. **Group B v2.5 Windowing, Continuation Retagging & Calibrated `res0_rel = 0.12` (`#f1379fe`, `sr-56@b6f86bf5`)**:
   - `argdense_k = 3`: `O(1)` 3-of-`n_win` tournament selection with replacement over `>32K` sessions (`2 * count(cat==6) + count(cat==7)` post-warmup) while keeping `one_win_per_sess = 1` (`exp_ep_toks ~ 0.675B`, `~1.86` projected passes in `4,800` steps).
   - Window-scoped `O(L)` `cat=7 -> cat=6` retagging whenever a continuation window starts at `a_lo > offs[s_idx, 0]`, eliminating false in-window bigram labels caused by truncated session prefixes.
   - Uninverted `compute_selection_plan` (`/ mean_q[repo]` cancellation removed) with calibrated `res0_rel = 0.12` (`~84.5%` `res==1` mass while retaining rare MultiLang repos) and `AsyncMetadataScanner` worker fix (`~6s` parallel scan).
4. **Smooth `[1.00, 2.20]` Epoch-Gated Genuine-`<think>` `extra/` + Post-Cooldown `PEMA / Sphere-SWA`**:
   - Scales `eff_extra_p_max = extra_p_max * clip((proj_primary_passes - 1.0) / 1.2, 0, 1)` (`~0.215` over `t in [0.25, 0.58]`, cosine-annealed to `0.0` at `t = 0.76`) over `auto_discover_subsets(require_think=True, allow_think_wrap=False)` (`{a, b1, b3, b4}`), preserving `~1.69` primary Tier-A epochs (`> 1.4`) so `[0.78, 1.00]` pure-train WSD cooldown `PEMA(gamma=2.50)` / `Sphere-SWA` averages converged iterates.

## 3-Seed Paired Unseen-Repo Ablation (`24` Runs on `/data/train` Holdout Repos, `0` `/data/dev` Reads)

| Arm | `ArgsOnly-LSE0` `mpt` | `BoundaryLexMixV` Layers | Mean Unseen `<tool_args>` BPB | Delta vs `A0` (`sr-16` ctrl) | Unseen `syn` BPB | Unseen `cpy` BPB |
|---|---:|---|---:|---:|---:|---:|
| `A0_sr16_ctrl` | `0.0` | `[]` | `2.57582` | `+0.00000` | `2.52770` | `2.76009` |
| `A1_lse0_mpt8` | `8.0` | `[]` | `2.61864` | `+0.04282 (0/3)` | `2.56312` | `2.83126` |
| `A1b_lse0_mpt4_eps20` | `4.0` | `[]` | `2.55898` | `-0.01684 (2/3)` | `2.50791` | `2.75455` |
| `A2_mpt4_blex_full3_pre` | `4.0` | `[3, 9, 15]` (pre-Smear) | `2.56737` | `-0.00845 (2/3)` | `2.51413` | `2.77123` |
| `A5_mpt4_blex_full3_post` | `4.0` | `[3, 9, 15]` (post-Smear) | `2.56486` | `-0.01096 (2/3)` | `2.51317` | `2.76282` |
| `A3_mpt4_blex_exit6_pre` | `4.0` | `[2, 5, 8, 11, 14, 17]` | `2.56320` | `-0.01262 (2/3)` | `2.51529` | `2.74667` |
| **`A4_mpt4_blex_both9_pre` (Selected)** | **`4.0`** | **`[2, 3, 5, 8, 9, 11, 14, 15, 17]`** | **`2.55697`** | **`-0.01885 (3/3)`** | **`2.50803`** | **`2.74440`** |
