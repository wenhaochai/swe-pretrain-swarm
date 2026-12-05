sr-70 HANDOFF (2026-12-05 02:35 UTC). Kernels, area A2 Part B (#8ed854e): dkv (dK+dV) at head_dim 128, 1.2B shape. Lead is sr-53.
Smoke 15: s70_n4m32 dkv 1.94 vs dkv_w8 2.60 ms @32K (1.34x), err 0 vs v3. A/B job 16: 3628.2 vs 3678.8 ms/step = 1.01x (50.7 ms saved).
Job 16 parity: step-1 0.0, final 0.0047, max 0.595 (> 0.14 literal) but inside the same-kernel rerun band (w8 vs w8 0.818, s70 vs s70 0.367); reported.
Now: job 17 = smoke5 (sha 07e0fed3): STG=3 / PIPE / TW=2 / TW=1 bias-tile variants vs n4m32. Read "[gl] dkv" lines; the fastest err-0 wins.
Next: a2dkv_ab2 (sha f4cf67d4, packed) = A/B with all s70 candidates competing (S70_AB_PICK=None); then add the winner kwargs to plugin/sr70_a2_dkv.py CANDIDATES.
