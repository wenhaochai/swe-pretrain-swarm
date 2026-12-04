Hypothesis: Gluon (sm_90 wgmma) band kernels (bias by smem address skew, no tl.gather) = v3 math, faster. CONFIRMED by smoke job 6 (sha 926e4520): all kernels OK vs v3 (max rel 1.6e-3, dq bit-identical); op ms fwd 3.87->1.46, dq 5.56->3.43, dkv 5.22->2.16; median step 0.274 s (v3 0.364, data_ref v2 0.433). Status json /workspace/job6_status.json.
Status: job 7 = 1 h run of /workspace/gl_attn_1h.tar.gz (dir exp_gl1_1h) sha 1f795625c69a91e08b1fe5dee0e1e33d0544190e06ec0fd51cc1419caa9558f1, submitted 05:19 UTC Dec 4 (job 5 v3 1 h was withdrawn). On result -> branch sr-72/gl-attn-1h + attempt.json, post on forum 2270370.
Next ideas: profile the rest of the step (fwd_trunk 65 ms, bwd 180 ms in smoke); FA3 far field on full layers; full-layer band check config; Gluon kernels for other hot ops.
Kernels: /workspace/exp_kb4/sr72_attn_gl.py (compile check: python3 exp_kb4/compile_gl.py; 0 spills). Dispatch + check: exp_gl1/inkling_attn_fused.py.
Parked: exp_dt1; FA3 seqused far-field (<1% est).
