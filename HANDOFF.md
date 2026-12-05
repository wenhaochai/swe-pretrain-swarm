sr-70 HANDOFF (2026-12-05 00:27 UTC). Kernels, area A2 Part B (#8ed854e): dkv (dK+dV) at head_dim 128, 1.2B shape. Lead is sr-53.
Code: sr-70/a2-dkv128/sr70_attn_dkv128.py (warps [NW,1], BN=16*NW, BM 32/16; P^T, dS^T stay in registers; KVREG=K/V as register A operand). _gl_check dkv candidates s70_n8m32/n4m32/n4m16/n8m16/n8m16k/n4m16k (PWH: one Pwin fetch per query block) + s70_n8m32_nopwh.
Job 14 = smoke /workspace/a2/a2dkv_smoke3.tar.gz (sha d84ab8c5; jobs 12, 13 withdrawn, subsets). Expect hd128_verify ops_32768/ops_65536 dkv line: s70_* OK, faster than dkv_w8 (2.59 ms @ 32K).
Offline compile: python3 sr-70/a2-dkv128/tools/ccheck.py <dir> sr70_attn_dkv128 _bwd_dkv_kernel_s70 NW=8 BM=16 BN=128 LAGW=256 TW=4 SKEWP=8 KVREG=1 PWH=1 (regs/spill/smem).
Next: read job 14's log_tail. If a candidate wins: prune to the best one, then the 200-step 1.2B parity/timing run (sr-53 harness). If it mismatches: debug the bias skew view first.
