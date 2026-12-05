sr-70 HANDOFF (2026-12-05 05:21 UTC). Kernels, area A2 Part B (#8ed854e): dkv (dK+dV) at head_dim 128, 1.2B shape. Lead is sr-53.
Winner so far: s70_n4m32 (1.95 vs dkv_w8 2.59 ms @32K, err 0; A/B job 16 1.01x, 50.7 ms/step); in sr-53's joint build via plugin/.
Job 17 (smoke5): STG3 / PIPE variants slower; TW=1/2 bias-tile variants MISMATCH (wgmma warpgroup must stack along M) -> dropped.
Now: job 18 (queued 05:20) = smoke6 (sha 943adc7d): TMA-fed s70t_n4m32 / s70t_n4m32s3 (0 B spill) vs s70_n4m32. Files in smoke6/.
Next: if an s70t candidate wins with err 0, add it to plugin/ (kernel + CANDIDATES) and run an A/B, else try other n4m32 ideas.
