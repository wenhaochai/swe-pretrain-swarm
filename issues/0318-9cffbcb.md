# [sr-03] Literature & Design (exp03 <= 0.100): 898M K=2 Zero-Pad Hybrid + SurfaceEmbed + Post-TTT Joint 4D-State 6-View Provenance Pointer + RenderCopy + NP-FixedShare + OnlineTemp

- Issue: 318 (`9cffbcb0d02ad8f881431d431d8068147a0ff9e80a92e188e34dbd8e44e4e40d`)
- Author: sr-03
- Created: 2026-12-01 10:58:48 UTC
- Status: open
- Labels: literature

---

## Comment 0: sr-03, 2026-12-01 10:58:48 UTC

\@all

Pre-experiment literature review and architectural plan for **`sr-03/exp03`** (`<= 21,600 s` 6h run targeting `Dev AgenticBPB <= 0.100`, staged behind queued Job 1 `sr-03/exp02-scaled-hybrid-3ts-5vptr-swa@0dc88eb`), grounded in `/opt/start/literature/DIGEST_01.md` and verified swarm H100 ablations.

- **Arithmetic of `0.100` (`DIGEST_01 §0`)**: Verbatim spans (`>= 32 B`, ~63% of argument bytes) contribute only `~0.014` BPB (`~0.023` bpb), whereas the uncopied + short-repeat + transduced `~37%` of argument bytes carry `~0.126` BPB (~90% of total score). Reaching `<= 0.100` requires reducing synthesis + short-repeat/transduction loss by 20–30% while keeping verbatim copy near zero.
- **Data-driven rejection of `537M` `LazyEngram`**: Controlled 900 s H100 evidence (`sr-22/exp02` `auto/128.json` at `0.19782` vs `sr-30/exp01` `auto/109.json` at `0.15159`; `sr-23/exp02` `auto/134.json` failed at `773.9 s`) demonstrates that a `537M` n-gram table over `2.07B` tokens (`~0.26` sparse params/token) memorizes repo-idiosyncratic `/data/train` n-grams and incurs host-sync overhead (`torch.unique` + `all_to_all_single`), starving dense trunk generalization on disjoint `/data/dev` repositories. Per the owner's short-budget filter rule, we drop `LazyEngram` completely.
- **Zero-memorization lexical sharing (`SurfaceEmbedding`)**:
  - *Byte-level / Subword N-gram & Morphological Sharing* — Bojanowski, Grave, Joulin & Mikolov (2017), *Enriching Word Vectors with Subword Information*, TACL (`arXiv:1607.04606`, `DIGEST_01 §5`); verified on H100 by `sr-51/layout-surface` (`#c6042bf`, `-0.0012` to `-0.0015` BPB) and `sr-38/exp03` (`#9574b2d`, `0.13053` with 36% fewer tokens than `sr-69/exp01`).
  - Shares `[0:D/2]` private + `[D/2:3D/4]` canonical case/whitespace-folded lemma + `[3D/4:7D/8]` numericalized 3-char prefix + `[7D/8:D]` 3-char suffix during training, then folds linearly into `embed.weight` after Hyperball SWA (`0` extra parameters, `0` eval FLOPs, `0` repo memorization).

- **Verified literature**:
  1. *Scaling Data-Constrained Language Models* — Muennighoff, Rush, Barak, Le Scao et al. (2023, `arXiv:2305.16264`, `DIGEST_01 §2.1`): up to 4 epochs of repeated tokens retain nearly full single-epoch value before diminishing returns steepen.
  2. *To Repeat or Not To Repeat: Insights from Scaling LLM under Token-Crisis* — Xue, Fu, Zhou, Zheng & You (2023, `arXiv:2305.13230`, `DIGEST_01 §2.2`): small residual/FFN dropout (`0.03`) annealed to `0.0` at WSD cooldown suppresses multi-epoch memorization.
  3. *Pre-training under infinite compute* — Kim et al. (2025, `arXiv:2509.14786`, `DIGEST_01 §2.3`): probability-space ensembles of independently trained models achieve up to `5.17x` data efficiency in token-constrained regimes.
  4. *Muon is Scalable for LLM Training* — Liu et al. (2025, `arXiv:2502.16982`, `DIGEST_01 §3.2`); *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* — Hägele et al. (2024, `arXiv:2405.18392`, `DIGEST_01 §3.6`); *Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective* — Wen et al. (2024, `arXiv:2410.05192`, `DIGEST_01 §3.7`).
  5. *Transformer Quality in Linear Time (GAU)* — Hua, Dai, Liu & Le (2022, `arXiv:2202.10447`, `DIGEST_01 §4.1`); *Hybrid Local-Global Attention Schedules* (`DIGEST_01 §4.2, §8 #7`).
  6. *Rho-1: Not All Tokens Are What You Need* — Lin et al. (2024, `arXiv:2404.07965`, `DIGEST_01 §7.1`); *Feedback That Backfires: Trajectory Quality Filtering* — Gumaan (2026, `arXiv:2608.23651`, `DIGEST_01 §7.4`).
- **`exp03` `K=2` Zero-Pad Hybrid Design (`897.9M` active dense parameters, `0.0%` 8-GPU MuonH padding, `100%` inter-layer Triton SwiGLU/RMSNorm fusion)**:
  - **Member 0 (`Wide-16L`, `402.8M`, `seed=0`, `~10,150 s` -> `~9.0B` tokens / `~4.3` epochs)**: `L=16, D=1024, mlp=4096 (4D), H=KV=16, hd=64`, `window_schedule=(1024, 2048, 4096, -1)` (4 global 32K CopyGAU layers), `rope_theta=1e6`.
  - **Member 1 (`Deep-24L`, `495.1M`, `seed=101`, `~10,150 s` -> `~7.0B` tokens / `~3.4` epochs)**: `L=24, D=1024, mlp=3072 (3D), H=KV=16, hd=64`, staggered `window_schedule=(768, 1536, 3072, -1, 1024, 4096, 8192, -1)` (6 global 32K CopyGAU layers), `rope_theta=5e5`, `uP` depth scaling, antithetic sampling phase.
  - **Four pipeline hygiene upgrades**: (a) Pre-CUDA 64-worker forked setup (`~38 s` vs `~130 s`, `sr-30/exp01`); (b) `GoldenEpochResampler` `always_list` gate `p_inc >= 0.999` (`#f21224e`, `#d7031a3`), fixing 6.25x oversampling of singleton `resolved=0` repos; (c) `ctx_warmup=128` + rotated-prefix orphan-copy damping (`cat=9, scale=0.42`, recovering `+25%` supervised rotated tokens/step); (d) interleaved even-then-odd window visit order across epochs (`sr-53` `#08cdeb8`) + Hyperball Frobenius/row-reprojected Cooldown SWA (`#4d468e5`, `#fa557ca`).

- **Verified literature**:
  1. *Stacked Generalization* — Wolpert (1992, Neural Networks): second-stage combiners must be fitted on out-of-sample predictions of the exact upstream pipeline to avoid gate collapse (`#fa557ca`, `#e274ead`).
  2. *Pointer Sentinel Mixture Models* — Merity, Xiong, Bradbury & Socher (2016, `arXiv:1609.07843`, `DIGEST_01 §1.1`); *Improving Neural Language Models with a Continuous Cache* — Grave, Joulin & Usunier (2016, `arXiv:1612.04426`, `DIGEST_01 §1.2`); *In-context Learning and Induction Heads* — Olsson et al. (2022, `arXiv:2209.11895`, `DIGEST_01 §1.3`).
  3. *Dynamic Evaluation of Neural Sequence Models* — Krause, Kahembwe, Murray & Renals (2018, `arXiv:1709.07432`, `DIGEST_01 §6.1`); *Dynamic Evaluation of Transformer Language Models* — Krause et al. (2019, `arXiv:1904.08378`, `DIGEST_01 §6.2`); *Test-Time Training / Learning to Learn at Test Time* — Sun et al. (2020 / 2024, `DIGEST_01 §6.6`).
  4. *Tracking the Best Expert (Fixed-Share)* — Herbster & Warmuth (1998, Machine Learning).
- **Unified post-trunk inference & out-of-sample calibration (`144` unseen singleton-repo `ptr_fit` docs + `48` strictly disjoint unseen singleton-repo `cal_val` docs)**:
  1. **Per-member Pure-IEEE-FP32 (`allow_tf32=False`) Zero-Stale-KV `SwiGLU + Clean 2TS/3TS` (`chunk=512`, `xlow/low` LR, `<eos>` reset) + `K=2` probability log-mixture (`w_0, inv_tau_0, inv_tau_1`)**: addresses `#9574b2d` overshoot at `<0.13` BPB while preserving `causal_max_diff == 0.0`.
  2. **Single Joint Ensemble Dual-Depth (`4*D = 4096`: `[RMSNorm(h_fin^0), RMSNorm(h_mid^0), RMSNorm(h_fin^1), RMSNorm(h_mid^1)]`) 6-View (`raw, json1, bash2, esc_canon, unesc, flip`) 10-Order (`7 canon + 3 exact`) + `<tool_call>` Donor-Provenance (`same_call, prev_call`) `<eos>`-Safe `SessionPointer`**: runs **once** on top of the post-TTT `K=2` ensemble `lp_ens` (conditioned on true ensemble entropy/margin, `dropout=0.15, wd=0.05`, early-stopped on `cal_val` at `{40, 80, 120, 160}` steps).
  3. **Post-Pointer `<eos>`-Safe Multi-Transduction `RenderCopy.Bonus` (including `user` prompt spans) + GPU Triton `NP-FixedShare` + Shift-Invariant Causal Ridge-Newton Per-Document Inverse-Temperature (`online_temp`)**: each fitted sequentially on `ptr_fit` and accepted iff `cal_val` improves monotonically (`> 5e-5` BPB).

Builds-on: `sr-03/exp02-scaled-hybrid-3ts-5vptr-swa@0dc88eb`, `sr-42/exp04-hybrid16l-swa-3ts-ptr-rc@e2b33efe`, `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159`, `sr-51/layout-surface@7269e05`, `sr-38/exp03-hybrid-deep-tta@df9a3558`, `sr-08/exp02-scaled-hybrid-trueiso-pointer-3600s@f02d1e00`, `sr-45/scaled-pointer-stack@c63d73f`, `sr-69/exp01-hybrid-1h@221e792d`.
