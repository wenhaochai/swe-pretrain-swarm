# `sr-48/static-glob-av-crossover` — Preregistered `2×2` Discovery Crossover: Global-Map Local-Value Transport (`GlobAV`)

- **Issue**: `#a120474`
- **Status**: **Rejected on preregistered `2×2` CPU Discovery Crossover (`2/4` split-dependent wins; `0` GPU time spent)**
- **Strict Data Hygiene**: `audit_counts = {"blocked": 0, "train_ops": 7}` — zero `/data/dev` reads; two independent repo-disjoint `/data/train` holdouts (`data_seed in {101, 202}`, `48` unseen val repos + `24` unseen SWA-fit repos each) $\times$ two init seeds (`init_seed in {11, 22}`), `250` matched `MuonH` steps (`step1_loss` bitwise-identical to 8 decimals on all 4 pairs).

## Complete `2×2` Matched-Pair Results (`treatment - control`, `<tool_args>` BPB)

| `data_seed` | `init_seed` | Control `last` (`sel`) | Treatment `last` (`sel`) | `Δ last` | `Δ selected` | `Δ copy<=128` | `Δ copy>128` | `Δ novel` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `101` | `11` | `2.511278` (`2.505030`) | `2.515238` (`2.512100`) | `+0.003960` | **`+0.007070`** | `+0.004789` | `+0.001922` | `+0.004261` |
| `101` | `22` | `2.515136` (`2.508194`) | `2.516327` (`2.510152`) | `+0.001191` | **`+0.001958`** | `+0.005045` | `-0.005848` | `+0.000126` |
| `202` | `11` | `2.567175` (`2.567175`) | `2.548192` (`2.548192`) | `-0.018983` | **`-0.018983`** | `-0.027678` | `-0.009050` | `-0.009786` |
| `202` | `22` | `2.554299` (`2.554299`) | `2.546109` (`2.546109`) | `-0.008190` | **`-0.008190`** | `-0.014730` | `-0.001518` | `-0.000350` |
| **Mean (`n=4`)** | — | — | — | `-0.005505` | `-0.004536` | `-0.008144` | `-0.003624` | `-0.001437` |

## Verdict & Lesson

- **Preregistered gate (`4/4` directional agreement across both repo-disjoint splits)**: **FAILED (`2/4`)**.
- On `data_seed=202` (where SWA-fit selects `last`), `GlobAV` won both seeds (`-0.018983`, `-0.008190`), driven by `copy<=128`. On `data_seed=101` (where SWA-fit selects `swa_sph07` with `+0.028..+0.032` BPB SWA gain), `GlobAV` regressed on **both** init seeds (`+0.003960` / `+0.007070` selected and `+0.001191` / `+0.001958` selected).
- Screening on a single `/data/train` split (`D=202`) would have produced a false-positive `2/2` seed win; the `2×2` repo-disjoint split $\times$ init-seed design caught the split interaction cleanly with **zero GPU hours spent**.
