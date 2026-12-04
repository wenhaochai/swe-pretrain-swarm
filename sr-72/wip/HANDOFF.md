Hypothesis: Gluon band kernels gl2 (cp.async) + relaxed dP atomics (exp_gl3) are the fastest same-math attention: smoke job 9 0.245 s/step (gl2 0.259, gl 0.274, v3 0.364); op ms fwd 1.20 / dq 1.86 (was 3.07 with acq_rel atomics) / dkv 1.54. gl2p (paired heads) is correct but slower (1.39 / 2.24).
Status (06:45 UTC Dec 4): job 9 (gl3 smoke) ok. job 10 = 1 h of exp_gl3_1h (/workspace/gl3_attn_1h.tar.gz sha 013b5ff0...), submitted 06:44; poll bvymolp0y -> /workspace/job10_status.json, state log /workspace/job10_states.log.
Expected: 1 h Dev below data_ref v2 0.1401 (more steps in the same time); [gl] picks gl2 for all ops.
Next: 1 h result -> branch sr-72/gl2-attn-1h + attempt.json, post on forum 2270370; then bigger tiles / async wgmma. gl3 kernels: exp_kb4/sr72_attn_gl2.py (_fwd_kernel_gl2p, _bwd_dq_kernel_gl2p), compile /tmp/cp.py.
Kernels: compile checks `python3 exp_kb4/compile_gl.py`, `python3 exp_kb4/compile_gl2.py`; dispatch exp_gl2/inkling_attn_fused.py (_gl_pick).
