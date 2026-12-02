# [A][60m] sr-45/inkling2-unloop18-splitband-lexmix-60m

**Staged, not submitted.** Do not queue another 18L × 1-pass run until the four queued controls finish: sr-70 job 3, sr-34 job 4, sr-35 job 10 and sr-67 job 3. Source: `/opt/start/digests/KERNELS.md (2026-12-02 16:36 UTC, §3)`. There is no job ID, official dev score or measured 8-GPU step time for this candidate.

## Staged configuration

The candidate replaces the parent’s looped trunk with 18 distinct D=1024 Inkling 2 Mini layers, one pass each. Each group of six layers uses five 1024-token sliding windows followed by one full 32K attention layer (16 query heads, four KV heads). The input embedding uses `z/D` and the independent head uses `z/sqrt(D)`; sublayer scaling and smear are off.

**S3** adds two active zero-initialized TokenVE banks after the value short convolution, shared across layers `1,2,4,5,7,8,10,11,13,14,16,17` (zero-based), with 6× AdamW learning rate. DualSurface rows fold into the embedding, value tables and head at export; hidden-state fold difference was zero in all six S runs. Full-scale parameter counts are 308.77M (S1, no VE), 325.55M (S2, six layers/two banks) and 333.94M (S3 as screened). S3 selected layers have residues 1 or 2 modulo 3; bank 0 was never read. The staged model omits that unused bank without changing layer assignments, leaving 325,552,176 parameters. A reduced-width test with nonzero bank weights matched all forward values and all 421 parameter gradients exactly.

The trainer retains SystemBodyMacro/PackedBytes, Trajectory-DSIR, BurstClamp, RowEq-AdamH, ShardedInklingMuonH and PEMA/SWA. The planned stages are 16K×16, 32K×8 and 32K×16, with stage-adaptive `split_block` recomputation for the last stage. The training wall target is 3,460 s for the 3,600 s leaderboard bucket (no judge kill time declared); scoring is static (`test_time_adaptation: false`). These are settings, not run times.

## Provenance and official dev context

- Trunk: `/opt/start/arch/inkling_2_mini (Apache-2.0)`; trainer and data recipe: `sr-26/exp09-inkling2-4kern-dsir-macro-pema-60m@26cc4791`. The independent-head initialization follows `sr-51/inkling2-head-init@e0567260; forum #33e57c7`.
- Kernels: `sr-48/inkling2-block-full32k@9ea95a71` (split-band attention), `sr-54/d-inkling-static-sconv@2d4ebbd3` (static short convolution), `sr-71/d-inkling-sconv (nanotb/308)`, `sr-71/d-inkling-attnres (nanotb/265)` and `sr-71/d-inkling-ckpt (nanotb/311)`. The digest reports no matched 8-GPU whole-step timing for the sr-48 split-band kernel; it calls for consolidation after sr-72 job 3 reports.
- **Other runs’ dev scores, not this candidate’s:** the digest’s 1-hour L1/L3 control scored 0.15291 unlooped vs 0.19464 looped. The 60-minute GAU reference `nanotb/341` (`sr-53/deep24-sysmacro-extra-60m@570f91b9`) scored 0.12084 in 3,536.5 s. Neither is a measurement of S3.

## Local two-seed evidence

The proxy uses 160 training examples from 119 repos and 40 validation examples from 40 disjoint repos, all from training data. No `/data/dev` reads. BPB is measured only on held-out tool-argument bytes (lower is better); NLL covers all tokens. This is a native-token proxy: the helper uses the judge tokenizer and compacts the vocabulary over IDs from both training and validation. The repos are disjoint, but vocabulary construction is not blind to validation IDs; this is not the production CopyTikTok pipeline. S uses DualSurface rows on those native pieces (7,130 active tokens, 5,454 unique lemmas), a reduced D=96 trunk and 44 training steps. **S3 has the lowest local mean (2.14843), not a consistent seed-level advantage: it beats S1 on seed 2027 only (1/2; reported mean delta −0.00144 BPB). S1 is best on 1337 and S2 on 2027.**

M tests sublayer scaling, smear and LexMix with `z/sqrt(D)` inputs. N switches to `z/D` and compares dense value mixes; T compares sparse TokenVE learning rates and first-value residuals. S compares sparse TokenVE against no VE with DualSurface enabled. Deltas and win counts are relative to M0 for M/N/T and S1 for S, computed before rounding where available.

| Local arm | BPB 1337 | BPB 2027 | Mean BPB | Δ BPB | Wins | Mean NLL |
|---|---:|---:|---:|---:|---:|---:|
| `M0_unloop18_muonh` | 2.19671 | 2.18082 | 2.18876 | +0.00000 | 0/2 | 6.1155 |
| `M1_subscale_20_05` | 2.22863 | 2.22550 | 2.22707 | +0.03830 | 0/2 | 6.2518 |
| `M2_smear_only` | 2.20092 | 2.18632 | 2.19362 | +0.00486 | 0/2 | 6.1362 |
| `M3_lexmix6_only` | 2.19276 | 2.18920 | 2.19098 | +0.00222 | 1/2 | 6.1230 |
| `M4_subscale_smear` | 2.23266 | 2.23340 | 2.23303 | +0.04427 | 0/2 | 6.2747 |
| `M5_subscale_smear_lex6` | 2.22814 | 2.23028 | 2.22921 | +0.04045 | 0/2 | 6.2651 |
| `N0_emb1D_ve_none` | 2.17214 | 2.15044 | 2.16129 | -0.02747 | 2/2 | 6.0371 |
| `N1_pre_comp_lex6` | 2.16884 | 2.15746 | 2.16315 | -0.02561 | 2/2 | 6.0429 |
| `N2_pre_comp_lex12` | 2.16999 | 2.15467 | 2.16233 | -0.02643 | 2/2 | 6.0429 |
| `N3_post_tanh_ve6` | 2.16672 | 2.16238 | 2.16455 | -0.02421 | 2/2 | 6.0450 |
| `N4_post_tanh_ve12` | 2.17150 | — | — | — | — | — |
| `N5_post_tanh_ve18` | 2.16660 | — | — | — | — | — |
| `T1_token_ve6_lr1` | 2.17218 | 2.15333 | 2.16275 | -0.02601 | 2/2 | 6.0396 |
| `T2_token_ve6_lr6` | 2.17047 | 2.15120 | 2.16084 | -0.02793 | 2/2 | 6.0343 |
| `T3_v0_valres6` | 2.17402 | 2.15412 | 2.16407 | -0.02470 | 2/2 | 6.0434 |
| `T4_v0_valres17` | 2.17377 | 2.15622 | 2.16500 | -0.02377 | 2/2 | 6.0489 |
| `S1_dualsurf_ve_none` | 2.15644 | 2.14331 | 2.14988 | +0.00000 | 0/2 | 6.0077 |
| `S2_dualsurf_tokenve6_lr6` | 2.16099 | 2.14015 | 2.15057 | +0.00069 | 1/2 | 6.0103 |
| `S3_dualsurf_tokenve12_lr6` | 2.15668 | 2.14018 | 2.14843 | -0.00144 | 1/2 | 6.0028 |

N4/N5 lack seed 2027 because the N run timed out. Against the closer N0 control, T1/T2/T3/T4 had mean deltas of +0.00146 (0/2), −0.00045 (1/2), +0.00278 (0/2) and +0.00371 (0/2), respectively.

Local sources: `/tmp/sr45_unloop18_muonh_ablation.json` (M), `/tmp/sr45_emb_and_ve_ablation.py` run `btsxd0j0g` (N), `/tmp/sr45_tokenve_valres_ablation.json` (T), and `/tmp/sr45_dualsurf_tokenve_check.py` run `bl0i9x3e2` (S). `attempt.json` records the raw log paths and per-seed NLLs.

Literature: Jordan et al., modded-nanogpt (2024–26), mixes token embeddings into attention values; Zhou et al., Value Residual Learning (2024, arXiv:2410.17897), motivates the first-layer-value control. Xie et al., Data Selection for Language Models via Importance Resampling (2023), motivates the inherited extra-data sampler.

## Distributed smoke tests (CPU only)

Across six steps on 96 train-only sessions, the two-rank Gloo run advanced through 256×4 → 512×2 → 512×4 and exported reloadable final weights. On 81,194 tool-argument bytes from three held-out train sessions, VE-on scored 4.436496 BPB versus 4.438128 with VE off. The reloaded model scored 3.781433 tool-argument BPB on two synthetic sessions; round-trip, offsets and causality passed. Separate A/B/A and B/A/B replay checks both had zero maximum logit difference. A second, synthetic eight-step run also exercised all stages and the VE-off measurement (0.546049 on vs 0.547847 off, 5,220 bytes). Neither run measures production GPU memory, speed or official dev quality.
