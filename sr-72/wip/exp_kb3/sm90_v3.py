"""Offline sm_90 ptxas regs / spills of the v3 dq kernel (tile / hyb) and data_ref_v2's, no GPU needed."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sm90_check as S
import triton
S.PTR.update(DRL="*bf16", RL="*bf16")
v3 = S._load(os.path.join(HERE, "sr72_attn_v3.py"), "v3")
base_mod = S._load(os.path.join(HERE, "ref2", "inkling_attn_fused.py"), "basek")
base = dict(GQA=4, HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=True)
for (BM, BN, NW, NS) in [(32, 32, 4, 2), (64, 64, 8, 2), (64, 64, 4, 2), (32, 64, 8, 2), (32, 64, 4, 2), (64, 32, 4, 2), (64, 64, 8, 3)]:
    for dense in (1, 0):
        for dp in (0, 1):
            if dp == 1 and (BM != BN or dense):
                continue
            off = BN if dp == 1 else BN - 1
            c = dict(base, BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + off), OFF=off, MASK_SPLIT=1, NOBIAS=0, DP_MODE=dp, DENSE=dense)
            print("v3.dq", (BM, BN, NW, NS), f"dense{dense} dp{dp}", S.compile_one(v3._bwd_dq_kernel, c, NW, NS), flush=True)
for dense in (1, 0):
    c = dict(base, BM=32, BN=64, LAGW=128, MAT=False, DENSE_DRL=bool(dense))
    print("base.dq", (32, 64, 8, 2), f"dense{dense}", S.compile_one(base_mod._bwd_dq_kernel, c, 8, 2), flush=True)
