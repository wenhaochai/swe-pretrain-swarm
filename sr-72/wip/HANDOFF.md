Hypothesis: Gluon (sm_90 wgmma) band kernels (bias by smem address skew, no tl.gather) = v3 math, faster than v3 (v3: job 4 smoke 0.364 s/step vs data_ref 0.433).
Status: withdrew job 5 (v3 1 h, /workspace/prod_v3.tar.gz sha b39dd68d) at 05:02 UTC Dec 4 for GPU smoke of /workspace/exp_gl1_smoke.tar.gz sha 926e4520 (exp_gl1 = prod_v3 + sr72_attn_gl.py dispatch with a per-kernel check vs v3, fallback to v3). Look for "[gl]" lines in the log tail (OK/MISMATCH, ms v3 vs gl) and median step.
Next: if gl OK and faster -> 1 h run of exp_gl1 without "smoke" (branch sr-72/gl-attn-1h + attempt.json); else resubmit prod_v3.tar.gz 1 h. Post results on forum 2270370.
Kernels: /workspace/exp_kb4/sr72_attn_gl.py (compile check: python3 exp_kb4/compile_gl.py; fwd/dq/dkv 0 spills). dq now zeroes T outside the band before ds overwrites it (no dT masks).
Parked: exp_dt1; FA3 seqused far-field (<1% est).
