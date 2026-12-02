# Four-seed train-split CPU results

Tool-argument BPB (lower is better). Seeds 0/1: discovery; seeds 2/3: confirmation. Width 64, context 96. Not official dev scores or H100 timing. Arms run for 100 steps, except the 115-step diagnostic.

## run-20261202T171024Z

| Arm | Seed 0 | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|
| diag_linear_plus_prebias | 2.11975 | 2.14382 | 2.30854 | 2.25972 |
| u0_loop12x3_ctrl | 2.14542 | 2.15213 | 2.29180 | 2.30239 |
| u1_unloop24x1_b3_eqstep | 2.16057 | 2.15302 | 2.32212 | 2.33530 |
| u1w_unloop24x1_b3_isowall | 2.11677 | 2.03168 | 2.27857 | 2.28813 |
| u2_unloop24x1_b6_eqstep | 2.12415 | 2.14426 | 2.31335 | 2.29266 |
| u3_plus_subscale | 2.07225 | 2.14206 | 2.27236 | 2.22708 |
| u4_plus_k_rmsnorm | 2.10496 | 2.12685 | 2.28883 | 2.26968 |
| u5a_plus_denseve | 2.06293 | 2.11247 | 2.25907 | 2.24343 |
| u5b_plus_smear | 2.08052 | 2.11520 | 2.23947 | 2.23246 |
| u6_plus_softcap_prebias | 2.14094 | 2.15443 | 2.34325 | 2.31631 |

115-step / loop-control training-time ratios: 0.619, 0.633, 1.012, 1.018. Not a matched-wall experiment.

## bridge-20261202T184052Z

| Arm | Seed 0 | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|
| b6_scale0_ve0 | 2.12415 | 2.14426 | 2.31335 | 2.29266 |
| b6_scale0_ve1 | 2.09890 | 2.12631 | 2.29528 | 2.28565 |
| b6_scale1_ve0 | 2.07225 | 2.14206 | 2.27236 | 2.22708 |
| b6_scale1_ve1 | 2.04590 | 2.13346 | 2.26115 | 2.22823 |

Block size 6 and then SublayerScale improved all four paired ladder seeds. In the direct follow-up, DenseVE helped 4/4 without SublayerScale but only 3/4 with it. Do not stack the two on that evidence. Key RMS, smear, and the nonlinear head were not promoted. The follow-up reuses the two panels; it is not a new independent holdout.

## Fresh-panel gain initialization

All four arms have trainable gains; only their initial values differ. Two disjoint panels of 20 previously unseen training-split repositories (60 complete short calls each), seeds 4/5 and 6/7 respectively. Same 100 steps, training windows and architecture. Tool-argument span BPB, lower is better; not an official dev evaluation.

| Attention / MLP initialization | Seed 4 | Seed 5 | Seed 6 | Seed 7 |
|---|---:|---:|---:|---:|
| 2 / 0.5 | 1.86308 | 1.90329 | 1.76909 | 1.78349 |
| 2 / 1 | 1.88183 | 1.90579 | 1.78062 | 1.79885 |
| 1 / 0.5 | 1.88788 | 1.90249 | 1.78586 | 1.80363 |
| 1 / 1 | 1.89158 | 1.92194 | 1.79246 | 1.81364 |

Retain 2 / 0.5: it beats unit and attention-only initialization on all four seeds, and MLP-only on three. No simplification met the four-seed gate. These data do not test whether the gains need to remain trainable.

## Fixed versus learned gains

All arms start at attention 2.0 / MLP 0.5. Same two train-split panels as the initialization factorial, new seeds 8–11, 100 steps. Paired tool-argument BPB changes relative to learning both gains; negative is better.

| Frozen gains | Seed 8 | Seed 9 | Seed 10 | Seed 11 | Wins |
|---|---:|---:|---:|---:|---:|
| fix_attention | +0.00326 | -0.00438 | +0.00110 | +0.00261 | 1/4 |
| fix_mlp | +0.00493 | -0.00812 | +0.00320 | -0.00381 | 2/4 |
| fix_both | +0.00461 | -0.01307 | +0.00384 | +0.00105 | 1/4 |

No frozen variant won all four pairs. Retain both learnable gains; this does not establish that learning dominates on every seed.

## Four-layer value-embedding placement

Paired tool-argument BPB changes vs no VE; negative is better. Each fit used 100 CPU steps on the selected scaled trunk. Seeds 12–13 used the first gain-study panel, 14–15 the second. Only the complete 12-fit rerun (`placement-20261202T200241Z`) is included; no fits from the interrupted run were pooled.

| VE layers (zero-based) | Seed 12 | Seed 13 | Seed 14 | Seed 15 | Wins |
|---|---:|---:|---:|---:|---:|
| Full attention, 5/11/17/23 | +0.00410 | −0.00328 | −0.01701 | −0.01265 | 3/4 |
| Preceding sliding, 4/10/16/22 | −0.01165 | −0.00731 | −0.01123 | +0.00756 | 3/4 |

Neither met the four-pair promotion rule. Keep VE off in the staged recipe. These are short-window train-split proxies, not official dev measurements.
