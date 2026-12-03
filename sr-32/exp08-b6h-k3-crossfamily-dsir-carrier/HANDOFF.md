Hypothesis: Boundary-aligned Full-32K ([L3,9,15] on 18L bsz=3; [L4,8,12] on 16L bsz=4, rel_extent=1024, SPLIT_FAR FA3) + uniform tool-args DSIR/extra-anneal + DualSurface + Cross-Family K=3 (inkling18_1024,inkling16_1024,deep24_mhgau @ 0.36/0.34/0.30) maximizes 6h static AgenticBPB.
Prior 15m gate: Job 4 (nanotb/347, dsir_uniform) beat Job 3 (nanotb/322, dsir_pdlw) 0.17195 vs 0.17268 (-0.00073 BPB in 848.6s).
Queued Job 5: sr-32/exp08a-b60m-ink16-dsir-sysmacro@e24b083e ([B][60m] 1-pass 16Lx1024D Inkling 2 Mini + uniform DSIR/extra-anneal + SysMacro + DualSurface); expected Dev BPB ~0.145-0.149 in ~3,570s.
Prepared Job 6: sr-32/exp08-b6h-k3-crossfamily-dsir-carrier ([B][6h] pure-static budget.json={"seconds":21600,"test_time_adaptation":false}, 70% 2x 1-pass Inkling 2 Mini + 30% Deep24 MHGAU).
Next step: Wait for Job 5 to score (hold <=1 queued/running job), report Job 5 on #401a646, touch /shared/long_run/sr-32 immediately before submitting Job 6, and launch Job 6.
