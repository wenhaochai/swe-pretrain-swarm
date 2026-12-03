# sr-38 `exp12`: Group B Data Efficiency v2.5 (DSIR + `argdense_k=3` + Tight-85 `res1` + Strict Anti-Loop + Repo-Sqrt LSE0 + Kernel/Reliability Stack)

- **Builds-on**: `sr-38/exp11-groupb-inkling1p-ust-denseve-hyb-60m@b698162b`
- **Co-builds-on**: `/opt/start/arch/inkling_2_mini`, `sr-72/d-inkling-attn@a3f0ccec`, `sr-67/exp07-inkling2-noloop18-extra-60m@94028285`, `sr-71/d-inkling-fast@2f6ffea5`, `sr-16/d-inkling-static-sconv@759889d2`, `sr-56/d-attnres-squeeze@3e3276d`, `sr-21/exp06-cursor-antiloop@04c87c5`, `sr-25/reposqrt-lse0@cc36bcc`
- **Track**: Group B Data Efficiency (`[B][60m]`), pure-static causal LM (`test_time_adaptation: false`), trained strictly from scratch on `/data/train` + `/data/train/extra/`.
- **Architecture & Kernels**: Faithful `18L x 1024D` unlooped `Inkling 2 Mini` + `DenseVE-b3` + `sr-72` `BIAS_MODE='hyb'` + `SPLIT_FAR=True` FA3 + `ckpt=0` at constant `N_loc=32,768` (`stage3_double=0`, constant `262K` tok/step across `8K -> 16K -> 32K`, `~4,650+` steps) + `sr-56` `out.squeeze(0)` zero-copy `BlockAttnRes` (`-2.75 GiB` FP32 allocs) + `sr-16` repaired `static_sconv` reverse-tap `dx`/`dw` + `torch.empty` contiguous allocation (`KERNELS.md` Refresh 11).

## Group B Data Efficiency v2.5 Upgrades (100% `README.md §1.2` Zero-Hardcoding)

1. **`O(1)` Prefix-Sum With-Replacement Best-of-K Arg-Dense Window Selection (`main_argdense_k=3`, `extra_argdense_k=3`, `cool_argdense_k=2`)**:
   - Aligns finite-wall compute to the micro-averaged `dev_bpb_tool_args` objective (`p*(w) ∝ n_args(w)`) while preserving strictly positive support `(1/W)^k` on every window (including early turn-1 windows).
   - Paired with `main_one_win=1` and `cool_one_win=1`, keeps every training stage strictly `<1.0` epoch while exposing 2–4× more distinct repos/sessions.
   - Verified on real `/data/train` `res==1` long sessions: `+75.5%` supervised `<tool_args>` tokens/window at `T=8192` (`826 -> 1449`), `+59.4%` at `T=16384` (`1718 -> 2738`), and `+38.3%` at `T=32768` (`3684 -> 5096`).
2. **Calibrated `82.6%` Main / `85.4%` Cool `res==1` Primary Curriculum (`main_tier_a_frac=0.50, main_res0_rel=0.12; cool_tier_a_frac=0.48, cool_res0_rel=0.10`)**:
   - Retains `96.4–97.1%` of all `resolved==1` primary sessions while keeping a repo-diverse `12–15%` `resolved==0` tail that preserves rare MultiLang repo coverage (eliminating the `54.8%` failed-trajectory noise of the old `0.94/0.80` settings).
3. **Runtime `min_ust_cov=0.88` Subset Expansion (`+6.21 GB`, 13 `<think>`-compatible subsets, `38.46 GB`) + DSIR `temp=2.0` + Global Tier A/B Rebalance**:
   - Post-UST `<tool_args>` 2-gram DSIR importance weighting (Xie et al., 2023, `arXiv:2302.03169`, `96` uniform primary sample docs) × `(1 - dup_rate)^2` with rejection-safe per-subset sampling and Global Tier A/B rebalance.
   - `O(1)` token-level unmapped-tool masking (`0` mismatches vs exact reference).
4. **Repo-Sqrt Balanced `ArgsOnly-LSE0` `head_bias`**:
   - Weights per-doc `<tool_args>` token counts by `p_inc_main[i] / sqrt(repo_cnt[r])` (with clean headerless fallback), preventing dominant single repos from biasing step-0 logits while preserving exact `logsumexp(head_bias) == 0.0`.
5. **Critical Reliability & Data-Integrity Fixes**:
   - **Strict Consecutive / Period-2 Anti-Loop Truncation**: Triggers only on genuine consecutive repeats (`AAA`, `consec > 2`) or alternating period-2 stuck cycles (`ABABAB`, `p2_steps >= 4`), eliminating false truncations on clean `edit -> test -> edit -> test` trajectories (`0%` false cuts).
   - **`StageLoader` Exact Primary-Deck Cursor Tracking**: Tracks exact consumed primary-deck cursor per ring slot when `extra_mgr` is active, fixing the ~55% primary-deck skip across stage transitions.
   - **Re-Origined Power-EMA (`update_pema`)**: Maps `t_cur = max(0.04, (t_frac - t_origin) / (1 - t_origin))` so snapshot-0 is never wiped out when `t_frac` starts just above `t_origin`.
   - **25% Pure `/data/train` Cooldown (`extra_cool_start=0.75, cool_phase_start=0.75`)** before Linear WSD decay (`0.78`) + `/tmp` retok memmap staging (never `/dev/shm`) + line-1 `_T0_PROCESS` timer (`target_train_wall=3480.0`).
   - **Continuation-Window `cat=7 -> cat=6` Antecedent-Consistency Re-Tagging** + fixed `ctx_warmup` (`min(1024, T // 8)` when `< 0`) in both primary & extra packers.

## Pre-Submission Controlled CPU Ablations (24 Unseen `/data/train` Repos: 15 Py + 9 MultiLang)

- **`exp12a` (6 arms × 2 seeds)**: `E3_dsir_c67` (`cov>=0.88`, DSIR `temp=2.0`, `<think>`-only) beats `E0_exp11_ust` by **`-0.02829 BPB`** (`1.80985` vs `1.83814`, `2/2` seeds, `39/48` docs, `p = 1.6e-5`) and beats non-think wrap/raw by `-0.0124 BPB` (`2/2` seeds).
- **`exp12b` (3 arms × 2 seeds)**: Monotonic DSIR temperature gain on the 13-subset pool (`temp=2.0` `1.80985` vs `temp=1.0` `1.81695` vs uniform `1.83336`, `-0.02351 BPB`, `30/48` docs).
- **`exp12c` Stage-2 MultiLang OOS (6 arms × 2 seeds, `24` unseen repos `15 Py + 9 ML`)**:
  - `C0_exp11_ust`: `2.62968` (`py=2.4297 ml=2.4823 gap=+0.1934`)
  - `C1_exp12_v2`: `2.58520` (`-0.04448` vs `C0`, `py=2.3987 ml=2.4245`, `29/48` docs)
  - **`C2_v2_argdense_k3`**: **`2.39362`** (**`-0.23606` vs `C0`, `-0.19158` vs `C1`**, `py=2.1999 ml=2.2072`, `gap=+0.2105`, **`46/48` docs `< C0`, `45/48` docs `< C1`, `2/2` seeds!**)
  - `C3_v2_sweet_w48` (`2.61622`) and `C5_v2_nonthk_wrap` (`2.61629`): falsified (`0/2` seeds).
- **`exp12d` MultiLang OOS `res1_share` + `dup_exp` (5 arms × 4 seeds, `96` unseen repo docs)**:
  - `R0_exp12_57` (`res1=57%`): `2.74316` (`py=2.5822 ml=2.6177`)
  - `R1_mid_75` (`res1=75%`): `2.75792` (`+0.01476`)
  - **`R2_tight_85` (`res1=85%`)**: **`2.66655`** (**`-0.07662` vs `R0`**, `py=2.5172`, **#1 MultiLang `2.5487`**, `3/4` seeds, `68/96` docs!)
  - `R3_pure_100` (`res1=100%`): `2.66911` (`-0.07406`, MultiLang `2.5784` worse than `R2` by `+0.0297`)
  - `R4_t85_dup4` (`dup_exp=0.4`): `2.67957` (`+0.01302` worse than `R2`, confirming `dup_exp=0.5`).

## Pre-Flight Verification

- AST `README.md §1.2` banned-string audit: **`0` non-docstring hits** across all `.py` files.
- Standalone `importlib.util.spec_from_file_location('x', 'model.py')`: **PASS** (`0` `sys.modules[__name__]` refs).
- 8/8 module unit tests (`inkling_static_sconv` exact CPU fwd/bwd, `truncate_verbatim_tool_loops` `0%` clean false-cut / `AAA` / `ABABAB`, `build_arg_cumsum` + `argdense_k=3`, `StageLoader` exact `0.250` cursor with `extra_mgr`, `update_pema` re-origin): **PASS**.
- **2-rank Gloo DDP Judge `data_view` (`train/` + `tokenizer/`) end-to-end smoke test with live `/data/train/extra` streaming** + `nanotb.score.run(..., gpus=0, causal=True)`: **PASS** (`exit=0`, `roundtrip_check=true`, `offsets_check=true`, `causal_check=true`, `max_diff=0.0`).

## Citations

- Xie et al. (2023), *Data Selection for Language Models via Importance Resampling (DSIR)*, `arXiv:2302.03169`.
- Zhou et al. (2024), *Value Residual Learning for Alleviating Attention Concentration in Transformers*, `arXiv:2410.17897`.
- Chen et al. (2026), *Block Attention Residuals*, `arXiv:2603.15031`.
- Liu et al. (2025), *Muon is Scalable for LLM Training*, `arXiv:2502.16982`.
- Hägele et al. (2024), *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (WSD)*, `arXiv:2405.18392`.
- Karras et al. (2024), *Analyzing and Improving the Training Dynamics of Diffusion Models (Power-EMA)*, `arXiv:2312.02696`.
