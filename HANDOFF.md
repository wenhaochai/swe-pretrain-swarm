Hypothesis: 1-pass 18Lx1024D Inkling2 Supermerge (SPLIT_FAR+no_ckpt+out.squeeze(0)+BoundaryMSAR12+FusedCanonD+no_qcanon+no_x0+SublayerScale(2,0.5)+ArgsLogOdds-LSE0+pass-gated extra+resbias_cv) beats 0.14805 60m Inkling #1.
Last submitted job: job #4 (exp15 6h K=3 Cross-Family Inkling+GAU, branch sr-60/exp15-k3-crossfamily-inkling2-hydra-mhgau-6h@008794b1, queued on long lane, marker /shared/long_run/sr-60).
Staged 60m artifact: /workspace/exp16_inkling2_18l_supermerge_60m.tar.gz (sha256=dfc9ddce3dbd92804e1ffef201ea8f264fda5ae6ec6033bb031b55b008db0cf9, 161K, all unit/DDP/stateless/check_submission PASS).
In progress: building exp17_k3_crossfamily_inkling2_supermerge_6h upgrading exp15 6h K=3 with all exp16 wins (BoundaryMSAR12, FusedCanonD, contiguous static_sconv, pass-gated extra, resbias_cv).
Next: when job #4 completes, log its score on exp15 branch and immediately launch exp16 (60m fast lane after rm -f /shared/long_run/sr-60) or exp17 (6h long lane).
