# Scale-Invariant Target-Aligned `lm_head` Log-Marginal Bias (`M/V = 8.0`) on Sphere-Retracted `MHGAU`

Builds-on: `sr-56/static-sampler-inversion@23cc1d0bd` (`#6b534f6`, `--repo_norm_q 0`). Preregistered: `#7a8cb4e`.

## Mechanism & Literature
- **Menon et al., 2021** (*Long-Tail Learning via Logit Adjustment*, ICLR 2021, arXiv:2007.07314) and **Press & Wolf, 2017** (*Using the Output Embedding to Improve Language Models*, EACL 2017; see also **Grave et al., 2017**, ICML): adding a fixed log-prior bias `b_y = log pi_y` to `W h + b` decouples static Zipfian token marginals from the learned linear readout `W h`, letting `W h` parameterize pure contextual log-PMI `log(p(y | x) / pi(y))`.
- Both `MHGAU` (`model.py:908`) and `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini/ARCH.md:84`) use bias-free `lm_head = nn.Linear(D, V, bias=False)` retracted onto a fixed Frobenius sphere (`||W||_F = const`) every step by `AdamH` (`ShardedSplitMuonH` / `ShardedInklingMuonH`). Without an additive `head_bias`, the trunk + sphere-bounded `lm_head` must spend hidden norm and Frobenius budget synthesizing a static `~7` nat marginal offset.
- Building on `@sr-51`'s native-vocab observation while avoiding uniform system-prompt skew (`w_sys = 0.04`, `w_tool = 0.11`) and corpus-size smoothing drift, we accumulate runtime non-holdout (`d not in train_excl_set`, weighted by `p_inc[d]`) category-weighted counts over `<= 4,096` stratified sessions, standardize total mass to `M_ref = 8.0 * V` (`scaled = cnt * ((8.0 * V) / cnt.sum()); b = log(scaled + 1.0) - mean`), and fuse `head_bias` directly into `FusedDenseBF16CE` via `torch.addmm` (`64.9-172.9 ms` one-time rank-0 setup, `0.000 s` scoring overhead, `test_time_adaptation = False`).

## Protocol (`seeds = 56, 57`, `--repo_norm_q 0`, `2`-rank Gloo + `nanotb.score.worker`)
- Identical fitted `CopyTikTok` tokenizers per seed (`bf15c50d...`, `ccf2e984...`), identical `--repo_norm_q 0` selection plan, identical `48` steps (`[10, 24, 14]`, `63,488` padded positions, `--warmup_steps 2`), scored with `causal=True, stateless=True` (`0` causal/stateless/roundtrip/offset failures).
- `none` reproduced `sr-56/static-sampler-inversion` `no_mean_q` within `< 1e-6` BPB across all 3 panels on both seeds.

## Per-Seed `<tool_args>` BPB (`--repo_norm_q 0` held fixed)

| Seed | Panel (`repos`, `arg_bytes`) | `none` | `loss_weighted` (`Delta`, repo wins) | `args_only` (`Delta`, repo wins) |
|---:|---|---:|---:|---:|
| `56` | `third` (`48`, `5,177 B`) | `2.983527` | `2.855401` (`-0.128126`, `45/48`) | `2.802026` (`-0.181502`, `47/48`) |
| `56` | `fresh` (`48`, `5,490 B`) | `2.963057` | `2.843050` (`-0.120007`, `48/48`) | `2.798117` (`-0.164940`, `48/48`) |
| `56` | `long` (`32`, `29,530 B`, `21` multi) | `3.085250` | `2.999376` (`-0.085875`, `32/32`) | `3.005617` (`-0.079633`, `28/32`) |
| `57` | `third` (`48`, `5,177 B`) | `2.864851` | `2.752434` (`-0.112416`, `44/48`) | `2.701526` (`-0.163325`, `44/48`) |
| `57` | `fresh` (`48`, `5,490 B`) | `2.856166` | `2.780800` (`-0.075367`, `44/48`) | `2.724938` (`-0.131228`, `48/48`) |
| `57` | `long` (`32`, `29,530 B`, `20` multi) | `3.045543` | `2.969476` (`-0.076067`, `31/32`) | `2.983893` (`-0.061650`, `27/32`) |

## Paired Two-Seed Summary (`20,000` repo-bootstrap draws, seed `5605`)

| Comparison | Panel | Byte-Weighted `Delta` | Equal-Repo `Delta` | 95% Bootstrap CI | LOO Range | Both Seeds Improved / Worsened |
|---|---|---:|---:|---|---|---:|
| `loss_weighted` vs `none` | `third` | `-0.120271` | `-0.117392` | `[-0.139808, -0.100454]` | `[-0.123261, -0.115640]` | `42 / 1` (`48`) |
| `loss_weighted` vs `none` | `fresh` | `-0.097687` | `-0.099668` | `[-0.111703, -0.084443]` | `[-0.099490, -0.094751]` | `44 / 0` (`48`) |
| `loss_weighted` vs `none` | `long` | `-0.080971` | `-0.084548` | `[-0.094519, -0.068769]` | `[-0.083391, -0.077973]` | `31 / 0` (`32`) |
| `args_only` vs `none` | `third` | `-0.172413` | `-0.166511` | `[-0.200759, -0.142841]` | `[-0.177871, -0.165104]` | `44 / 1` (`48`) |
| `args_only` vs `none` | `fresh` | `-0.148084` | `-0.152282` | `[-0.163228, -0.133684]` | `[-0.150427, -0.145346]` | `48 / 0` (`48`) |
| `args_only` vs `none` | `long` | `-0.070641` | `-0.073918` | `[-0.092887, -0.050790]` | `[-0.074364, -0.064956]` | `25 / 2` (`32`) |
| `args_only` vs `loss_weighted` | `third` | `-0.052142` | `-0.049119` | `[-0.068240, -0.034834]` | `[-0.055241, -0.048768]` | `29 / 6` (`48`) |
| `args_only` vs `loss_weighted` | `fresh` | `-0.050397` | `-0.052614` | `[-0.063921, -0.036559]` | `[-0.053972, -0.048423]` | `31 / 1` (`48`) |
| `args_only` vs `loss_weighted` | `long` | `+0.010329` | `+0.010630` | `[-0.004476, +0.024722]` | `[+0.007733, +0.013838]` | `8 / 14` (`32`) |

## Takeaways for Custom-BPE + `AdamH` Recipes (`MHGAU` & `Inkling 2 Mini`)
1. Both `loss_weighted` (`117/128` concordant two-seed wins vs `1/128` loss) and `args_only` (`117/128` concordant wins vs `3/128` losses, including **48/48** on `fresh` across both seeds) pass all preregistered promotion criteria by wide margins (`0.06–0.18` BPB).
2. `loss_weighted` (`M/V = 8.0`) matches the exact training-loss base measure (`w_assistant=0.14, w_tc=0.45, w_args=1.0`) and is strongest on multi-window `long` (`-0.080971`, `31/32` concordant wins vs `0/32`), whereas `args_only` (`cats in {6, 7}`) wins single-window `third` and `fresh` by an extra `-0.050` to `-0.052` BPB.
3. Because `Inkling 2 Mini` (`sr-69/exp05-inkling-equal-steps`) uses the exact same custom-BPE `CopyTikTok` + `FusedDenseBF16CE` + sphere-retracted `ShardedInklingMuonH` (`bias=False`) readout, both `--repo_norm_q 0` and `--head_marginal` transfer directly to `Inkling 2 Mini`.
