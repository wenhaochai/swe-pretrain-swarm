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
