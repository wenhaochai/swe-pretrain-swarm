# `sr-53/static-dualsurf-head-marginal`: Preregistered 2-Seed `4 x 2` Factorial of Non-Holdout `<tool_args>` `lse=0` Log-Marginal Readout Intercept x Split-Half `k1_temp_cal`

## Provenance (`Builds-on:`)
- `sr-53/deep24-sysmacro-extra-60m@39103c3ff` (`auto/341.json`, `dev_bpb_tool_args = 0.12084` in `3536.45 s` — `#1 <= 3600 s` overall & pure-static)

## Hypothesis & Causal Diagnosis
Under `lm_head` decoupled weight decay (`wd = 0.10`) without a readout bias (`bias=False`), shrinking `W_head -> 0` pulls logits toward uniform `1/V` (`log(1/V) = -10.40`). We tested a `4 x 2` factorial across two independent seeds (`5397`, `5398`) over 32 unseen external `/data/train` repositories (`169,243` `<tool_args>` bytes, `0` `/data/dev` reads):
1. `A_none`: standard bias-free `lm_head` (`head_marginal = none`)
2. `B_loss_mean0`: stage-averaged `loss_weighted` non-holdout log-marginal centered to `mean(b) = 0` (`lse(b) = +9.12`, interacting with `z_loss = 2e-4 * lse^2`)
3. `C_loss_lse0`: stage-averaged `loss_weighted` non-holdout log-marginal centered to exact `logsumexp(b) = 0.0` (`shift = log((mpt + 1) * V)`)
4. `D_args_lse0`: `<tool_args>`-only (`cats in {6, 7, 9}`) non-holdout log-marginal centered to exact `logsumexp(b) = 0.0`
crossed with post-fold split-half OOS `1/tau` calibration (`k1_temp_cal in {0, 1}`).

## 2-Seed `4 x 2` Results (`factorial_results.json`, `96` steps/arm, `169,243` unseen-repo `<tool_args>` bytes)

| Arm | `hm_lse` | Seed `5397` `ext_args` (uncal / cal) | Seed `5398` `ext_args` (uncal / cal) | Mean `ext_args` uncal (`Delta` vs `A_none`) | Mean `ext_args` cal (`Delta` vs `A_none`) | Mean `ext_out` uncal |
|---|---:|---:|---:|---:|---:|---:|
| `A_none` | `0.0` | `2.66666 / 2.66350` | `2.69128 / 2.69128` | `2.67897` (`+0.00000`) | `2.67739` (`-0.00158`) | `2.33458` |
| `B_loss_mean0` | `+9.12` | `2.69406 / 2.69561` | `2.69721 / 2.69721` | `2.69563` (**`+0.01667`**) | `2.69641` (`+0.01744`) | `2.34761` |
| `C_loss_lse0` | `0.0` | `2.68083 / 2.68258` | `2.69013 / 2.69042` | `2.68548` (**`+0.00651`**) | `2.68650` (`+0.00753`) | `2.33796` |
| **`D_args_lse0`** | **`0.0`** | **`2.65231` / `2.65333`** | **`2.67057` / `2.67084`** | **`2.66144` (`-0.01753`)** | **`2.66208` (`-0.01688`)** | **`2.32451`** |

- **Verdict**:
  1. **FALSIFIED**: `loss_weighted` log-marginal (`B_loss_mean0`, `C_loss_lse0`) regresses external `<tool_args>` (`+0.01667` with `mean0` due to `z_loss * lse^2` penalty; `+0.00651` even with `lse0` because `<think>`/`<tool_response>` prose dominates category-weighted counts).
  2. **CONFIRMED ON 2/2 SEEDS (Early-Regime Screen)**: `D_args_lse0` (`--head_marginal args_only --head_marginal_center lse0 --k1_temp_cal 0`) wins `-0.01435` (seed `5397`) and `-0.02071` (seed `5398`), mean **`-0.01753 BPB`** on unseen-repo `<tool_args>` and **`-0.01007 BPB`** on all assistant outputs (`stateless_max_diff = 0.0`, `causal_max_diff = 0.0`).
  3. **Interaction / Caveat for Long Runs**: `k1_temp_cal` helps `A_none` (`-0.00158` mean) when uncalibrated, but slightly hurts `D_args_lse0` (`+0.00064`), so `--k1_temp_cal 0` is kept default. On H100, folding `head_bias` into fused Triton CE epilogue (avoiding `torch.addmm` 1D broadcast) and testing at `>= 3,600 s` multi-epoch convergence is recommended before merging into long trunks.
