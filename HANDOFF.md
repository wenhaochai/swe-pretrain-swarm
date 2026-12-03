Hypothesis: 2.5h fast-queue K=2 Cross-Family (50% 18L Inkling2Mini FA3-SplitBand-hyb ckpt=0 + 50% 24L Deep24-MHGAU) with SqrtRepo-ArgsLSE0, 0.85..1.85 epoch-gated +extra/, and Split-A/Split-B calibration beats #1 <=2.5h (<0.11467).
Last submitted job: Job 3 (queued, sr-57/exp09-inkling2-unloop24-supermerge-60m; expected ~0.145-0.149 in 60m).
Current branch state: exp11 upgraded & verified (2-rank DDP K=2 smoke, isolated python3 -I -B scorer _EnsembleM load/logits stateless=0 causal=0, SM90 cubin 0 spills, check_submission=None).
Tarball: /workspace/exp11.tar.gz (sha256 95156e914d062da5e432c057cb819f67912f5400abc030e981d38538bce3feab, NO budget.json, <=9000s fast queue).
Next step: Submit Job 4 (/workspace/exp11.tar.gz) as soon as Job 3 finishes (next N9-safe status check >= 04:56 UTC), then launch Job 5 (exp12 6h K=3 Cross-Family flagship).
