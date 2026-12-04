Hypothesis: Gluon band kernels (gl, smoke job 6: 0.274 s/step vs v3 0.364) + cp.async double-buffered gl2 variants (exp_kb4/sr72_attn_gl2.py, 0 spills: fwd 232 / dq 240 / dkv 252 regs) are faster still; exp_gl2 checks v3/gl/gl2 per kernel and runs the fastest one matching v3.
Status (05:38 UTC Dec 4): job 7 (gl 1 h) WITHDRAWN; job 8 = smoke of exp_gl2 (/workspace/exp_gl2_smoke.tar.gz sha 0b29feaa...). Next call = 1 h of exp_gl2_1h (/workspace/gl2_attn_1h.tar.gz sha 64289294...) if job 8 ok (else gl_attn_1h.tar.gz). Poll: sandboxctl status 8 -> /workspace/job8_status.json.
Expected: [gl] lines show gl2 OK and faster than gl (esp. fwd/dq); median step < 0.274 s.
Next: branch sr-72/gl-attn-1h (or gl2) + attempt.json on the 1 h result, post on forum 2270370; then bigger tiles / 2 warpgroups / async wgmma.
Kernels: compile checks `python3 exp_kb4/compile_gl.py`, `python3 exp_kb4/compile_gl2.py`; dispatch exp_gl2/inkling_attn_fused.py (_gl_pick).
