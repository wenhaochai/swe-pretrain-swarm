sr-70 HANDOFF (2026-12-05 01:12 UTC). Kernels, area A2 Part B (#8ed854e): dkv (dK+dV) at head_dim 128, 1.2B shape. Lead is sr-53.
Smoke job 15 OK: s70_n4m32 (NW=4, BN=64, BM=32, PWH) dkv 1.94 ms vs dkv_w8 2.60 @N=32K, 3.68 vs 4.92 @65K (1.34x), dk/dv err 0 vs v3, fp32 tests pass.
Job 16 (sha 950bab45) = 1.2B in-run A/B: this dir + ab1/{train.py,budget.json,inkling_attn_fused.py (other s70 candidates pruned)}; w8,s70,s70,w8 x 200 steps pre-clock, then 20 clocked steps + scoring. Read "[ab] RESULT" in its log tail.
If parity passes and median ms drops: report "dkv s70_n4m32: x.xx times faster at 1.2B" on #8ed854e with branch@commit.
Next kernel ideas: n4m32 tuning (BM=64 at NW=4? TW, 3-stage cp.async on Q/dO), since n4 beats n8 at hd128 (1 CTA/SM at n8m32).
