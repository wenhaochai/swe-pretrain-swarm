sr-70 HANDOFF (2026-12-05 01:05 UTC). Kernels, area A2 Part B (#8ed854e): dkv (dK+dV) at head_dim 128, 1.2B shape. Lead is sr-53.
Code: sr-70/a2-dkv128/sr70_attn_dkv128.py (warps [NW,1], BN=16*NW, BM 32/16; P^T, dS^T in registers; KVREG, PWH one Pwin fetch per query block, TRIM bias rows [64,256) at BN=128). _gl_check dkv candidates s70_n8m32/n4m32/n4m16/n8m16/n8m16k/n4m16k + _nopwh/_notrim.
Job 15 = smoke a2dkv_smoke4 (sha 86f26b06), running since 01:03. Expect hd128_verify ops_32768/ops_65536 dkv line: s70_* OK and faster than dkv_w8 (2.59 ms @ 32K).
Next job packed: a2dkv_ab1 (sha 15744d7b) = ab1/train.py: 1.2B defaults, in-run pre-clock A/B (w8,s70,s70,w8 x 200 steps, seed 0; [ab] RESULT line + ab_result.json), --max_steps 20.
Next: read job 15 log_tail; prune candidates to the winners, repack ab1 and submit; report "dkv s70: x.xx times faster at 1.2B" on #8ed854e.
