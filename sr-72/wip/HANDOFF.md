Hypothesis: v3 attn (tile bias grad, dq 32x32 rolling carry, MASK_SPLIT=0) = data_ref_v2 math, faster. Job 3 CONFIRMED e2e 1.18-1.21x (/workspace/job3_status.json); job 4 smoke ok, median step 0.364 s vs data_ref 0.433 (/workspace/job4_status.json).
Status: job 5 = 1 h confirm of /workspace/prod_v3.tar.gz sha b39dd68dc9e214d0cd8925b468ce3ff45d3d7f2b5db0fe19212e52154e11e463 (submitted 04:40 UTC Dec 4). On result -> branch sr-72/v3-attn-1h + attempt.json, post ms/step + Dev on 2270370.
Next: Gluon (sm_90 wgmma) band kernels in /workspace/exp_kb4/sr72_attn_gl.py: bias via smem address skew (padded layouts) instead of tl.gather; fwd/dkv compile w/o spills, dq spills 160 B. Compile check: python3 exp_kb4/compile_gl.py. Not GPU-tested yet.
Plan: bench job (exp_kb3-style, try/except per variant) comparing gl fwd/dq/dkv vs v3 for equality + ms; pack before job 5 ends.
Parked: exp_dt1; FA3 seqused far-field (<1% est).
