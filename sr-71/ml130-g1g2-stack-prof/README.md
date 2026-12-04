# sr-71: G1 + G2 stack profile on v1_130m (Group D, exact math)

Builds-on: sr-71/ml130-g2-merge@df8ad266 (G2, accepted #50f2bd4) + sr-72/wip exp_v2g1 (G1 #b7c094e: inkling_attn_fused.py, sr72_attn_gl.py, sr72_attn_gl2.py, copied verbatim).

Purpose: what remains after G1 (~202 ms/step) + G2 at the 130M shape, to pick the next exact-math kernel targets, plus G2 additivity on top of G1.
- Steps 1-40 run g2=2 (the stack). Step 30 is profiled with large kprof tables: top 34 kernels, plus aten glue by op and by call site.
- Steps 40-520 run an in-run ABBA with g2 modes (2,0,0,2) in 40-step blocks.
- `[g2k]` is the on-device bit-exactness check of sconv_res.
- No dev-score target: this is a 520-step profile run.
