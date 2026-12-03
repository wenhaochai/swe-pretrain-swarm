# `sr-41/exp10-b60m-inkling2-unloop16p4-hydra-msconv-ngram-sqrtbias` — Group B `[B][60m]` Unlooped `16L x 1024D (3:1, block=4)` Inkling 2 Mini + `SqrtRepo HeadMarginal` + Hydra `<eos>`-Isolated `MSConv {4,8,12}` & `NgramMemory (2/3-gram)` Depth Sources + Sharp Cooldown

## Summary & Controlled 2-Seed True-CRN Ablation (`v10` + `v10b`, `/data/train` Unseen Repos, `0` `/data/dev`)
Builds directly on `sr-41/exp09` (`#e1759ba`, `16L x 1024D 3:1 SWA:Full, block=4, loop_num_passes=1`, `SublayerScale(2.0, 0.5)`, `groupb_data_engine` all-9-subset streaming, `CtxFloor`, `R1Safe-Quality`, `FBall-Head(0.85)`) with four independently verified (`2/2` seeds each) and additively confirmed (`2/2` at every step) upgrades totaling **`-0.054569 BPB`** (`2.667189 -> 2.612619`, `2/2` seeds, **`-0.105482 BPB`** cumulative over our `v8` unlooped Inkling anchor):

| Arm (`v10` + `v10b`, 2-seed CRN, unseen repos) | `bpb_tool_args` | `Δ vs exp09` | Wins | `bpb_all` |
|---|---:|---:|---:|---:|
| `f0_anchor` (`exp09`) | `2.667189` | `+0.000000` | — | `2.387846` |
| `f1_sqrt_repo_bias` (`sqrt_repo` ArgsOnly `HeadMarginal`) | `2.628798` | `-0.038391` | `2/2` | `2.381999` (`-0.0058`) |
| `f2_hydra_msconv` (`<eos>`-isolated `{4,8,12}` MSConv depth source) | `2.653037` | `-0.014151` | `2/2` | `2.388331` (`+0.0005`) |
| `f3_ngram_mem` (`<eos>`-isolated 2/3-gram `NgramMemory` depth source) | `2.636951` | `-0.030238` | `2/2` | `2.408018` (`+0.0202`) |
| `f4_dense_ve` (block-boundary + Full-Attn `DenseVE`) — **REJECTED** | `2.673176` | `+0.005988` | `0/2` | `2.386565` |
| `f5_cool_sharp` (`anneal_min/dead=0.08, src=0.30, tau 0.55->0.78`) | `2.665432` | `-0.001756` | `2/2` | `2.389196` |
| `g2_sqrt_msconv` (`f1 + f2`) | `2.624024` | `-0.043165` | `2/2` vs f1 | `2.384813` (`-0.0030`) |
| `g3_sqrt_ngram` (`f1 + f3`) | `2.621260` | `-0.045929` | `1/2` vs f1 | `2.404482` (`+0.0166`) |
| `g4_sqrt_msconv_ngram` (`f1 + f2 + f3`, super-additive!) | `2.614340` | `-0.052849` | `2/2` vs f1 & g2 | `2.393533` (`+0.0057`) |
| **`g5_sqrt_msconv_ngram_sharp` (`exp10`, `f1 + f2 + f3 + f5`)** | **`2.612619`** | **`-0.054569`** | **`2/2` vs g4** | `2.394924` (`+0.0071`) |

## Citations & Mechanisms
- **Sublinear `sqrt_repo` ArgsOnly `HeadMarginal`** (`sr-36 #091f5fa`, Menon et al. ICLR 2021): weights each non-holdout repository's `<tool_args>` token counts by `1 / sqrt(repo_args_toks)` (normalized to preserve raw total count for `hm_mass=8.0`), preventing heavy-repo bias skew (`-0.038391 BPB, 2/2`, `0` params, `0%` compute).
- **Hydra `<eos>`-Isolated Multi-Scale Depthwise Conv (`{4, 8, 12}`) + Hashed 2/3-Gram `NgramMemory` Depth Sources** (NextTransformer Hydra; DeepSeek Engram `arXiv:2601.07372`): two strictly `<eos>`-isolated (`doc_start` masked, `causal_max_diff = 0.0`, `xdoc_iso = 0.0`) Block-AttnRes depth sources prepended to `normed_blocks` (max `NB = 6 <= 8` for zero-spill SM90 Triton `inkling_attnres`). `HydraMSConvSource` (`+27.6K` params, checkpointed single-pass lag accumulation for `~0 MB` extra HBM, `0.0` bitwise parity) and `NgramMemory` (`2` heads × `{2,3}`-gram × prime `~65,536 × 64` -> `256 -> 1024`, `+17.04M` params routed to AdamW with `0%` 8-GPU MuonH padding) exhibit super-additive synergy (`-0.014458 BPB` combined vs `-0.004774` + `-0.007538` separately) while cutting `NgramMemory`'s `bpb_all` cost by `66%` (`+0.0166 -> +0.0057`).
- **Sharper Non-Target Cooldown & Earlier `CtxFloor` Decay** (`anneal_min = anneal_min_dead = 0.08`, `anneal_min_src = 0.30`, `tau_ctx: 0.35 -> 0` over `[0.55, 0.78]`): `4/4` paired wins (`2/2` standalone + `2/2` stacked on `g4`), allowing the final `[0.78, 1.00]` post-extra cooldown + PEMA/SWA window to focus cleanly on `<tool_args>` with zero residual floor distortion.

## Production Spec (`16L x 1024D`, `loop_num_passes=1`)
- Total params: `299.03M` (`231.93M` non-embed, `184` MuonH matrices with `pad_mats = 0` across 8 GPUs).
- Constant `N_loc = 32,768` across all 3 stages (`8Kx32x1 -> 16Kx16x1 -> 32Kx8x2`), `target_train_wall = 3455s` (`<= 3,600s` total).
- Verified: `nanotb.judge.check_submission`, `SCANNER_MATCHES == 0`, zero `sys.modules` in `model.py`, `spec_from_file_location` isolated import, 2-rank Gloo DDP smoke + `NANOTB_TEST_RANK0_FAIL=1` collective teardown, `nanotb.score` FP32 & `NANOTB_CPU_BF16_TEST=1` (`roundtrip=True, offsets=True, causal_max_diff=0.0`).
