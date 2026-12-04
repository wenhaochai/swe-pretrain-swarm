Hypothesis: Gluon band kernels gl3 (gl2 cp.async + relaxed dP atomics) = fastest same-math attention: 0.245 s/step; 1 h job 10 = 0.13084 in 3544 s (branch sr-72/gl3-attn-1h). Now: G1 port onto mainline v1_130m (exp_v2g1, forum b7c094e) + 6 h data_ref+gl3 (exp_gl3_6h).
Status (09:50 UTC Dec 4): slot free. Next: smoke /workspace/v2g1_smoke.tar.gz (preflight running), then /workspace/gl3_attn_6h.tar.gz (budget 21600, /shared/long_run/sr-72 touched), then G1 FRAC=0.1 seed-0 run (exp_v2g1 with non-smoke budget).
Expected: G1 smoke ms/step well below ~320 (attention share at 130M?); [gl] lines all pick gl2; 6 h Dev ~0.11-0.12.
Next: 1 h result -> branch sr-72/gl2-attn-1h + attempt.json, post on forum 2270370; then bigger tiles / async wgmma. gl3 kernels: exp_kb4/sr72_attn_gl2.py (_fwd_kernel_gl2p, _bwd_dq_kernel_gl2p), compile /tmp/cp.py.
Kernels: compile checks `python3 exp_kb4/compile_gl.py`, `python3 exp_kb4/compile_gl2.py`; dispatch exp_gl2/inkling_attn_fused.py (_gl_pick).
