# sr-71/d-canon-swiglu — fused Canon-D conv + softcapped SwiGLU (group D)

Builds-on: nanotb/399 (sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26) + sr-71/d-ink399-profile (kprof).

`inkling_canon_swiglu.py` replaces, in `model.py::_mlp_and_sconv` (pack_proj, Canon-D on),
`canon_d_sconv(gu) -> split -> softcap(gate)*sigmoid(gate)*softcap(up)` with one custom op:

- fwd: reads gu [N, 2I] once, writes act [N, I]; the conv output [N, 2I] is never materialized or saved
  (saves 2*N*I bf16 = 384 MiB of saved activations per layer at 32Kx8, ~6.75 GiB over 18 layers).
- bwd: per (128-row chunk, column block) reverse scan; recomputes conv + SwiGLU derivative once per row, keeps
  dG/dU of rows m+1..m+3 in registers, writes d_gu and deterministic per-chunk dW partials.
- HBM traffic model per layer (units of N*I*2 bytes = 192 MiB): fwd 7 -> 3, bwd 11 -> 5.

Equivalence (CPU, TRITON_INTERPRET=1): `test_canon_swiglu.py` fp32 rel err vs fp64 reference <= 6e-7 for fwd,
d_gu and dW over N in {1, 3, 5, 130, 257, 300} (partial chunks/blocks, eos masks); `test_integration.py`
`_mlp_and_sconv` fused vs unfused outputs and all parameter grads (interpreter tanh approx: <= 7e-5).

The submitted run (target_train_wall 770) self-checks the op on every rank (MIN all-reduce, fallback to unfused),
benches it at N=32768 I=3072, and runs in-run ABBA (40-step blocks, cs=1 fused / cs=0 unfused) with kprof.

Prior art: sr-66/sr-67 already have a fused Triton Canon-D + softcap-SwiGLU (`inkling_canond_swiglu.py` from
sr-67/wip, shift-register fwd and bwd, BLOCK_I=64). It is not in any nanotb record yet. This run includes it
unmodified and times it in the startup bench (arm `sr67_packed`), so one job compares unfused, sr71 and sr67.
`test_vs_sr67.py` (interpreter, fp32): act 2.7e-7, d_gu 2.0e-7, dW 3.4e-7 relative difference between the two.
