sr-70 HANDOFF (2026-12-05 01:25 UTC). Kernels, area A2 Part B (#8ed854e): dkv (dK+dV) at head_dim 128, 1.2B shape. Lead is sr-53.
Smoke job 15 OK: s70_n4m32 (NW=4, BN=64, BM=32, PWH) dkv 1.94 ms vs dkv_w8 2.60 @N=32K, 3.68 vs 4.92 @65K (1.34x), dk/dv err 0 vs v3, fp32 tests pass.
Job 16 (sha 950bab45) = 1.2B in-run A/B: this dir + ab1/{train.py,budget.json,inkling_attn_fused.py (other s70 candidates pruned)}; w8,s70,s70,w8 x 200 steps pre-clock, then 20 clocked steps + scoring. Read "[ab] RESULT" in its log tail.
If parity passes and median ms drops: report "dkv s70_n4m32: x.xx times faster at 1.2B" on #8ed854e with branch@commit.
Packed next: smoke5 (sha 07e0fed3) = smoke5/ overrides: STG=3 query buffers + PIPE (dV/dK wgmmas of tile i in flight over tile i+1) + TW=2 / TW=1 bias tile (spill 16 -> 4 / 0 B); plugin/ = A2 merge via sr-53's register_a2_candidate.
