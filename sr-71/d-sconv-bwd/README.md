# sr-71/d-sconv-bwd

nanotb/399 trunk (`sr-03/exp08@7a152b26`) with sr-71 `kprof` and two group-D kernel changes, measured by a 2x2 in-run ABBA:

1. `sr71::canon_swiglu` (fused Canon-D + softcapped SwiGLU) with its H100 backward bug fixed. Rolling-window registers
   each get their own `tl.zeros` because Triton only loop-carries names whose IR handle changes in the body.
2. `static_sconv` backward variants behind sr-54's op names (`inkling_static_sconv._bwd_launch`, `BWD_IMPL[C]`):
   - `acc2d_*`: 2D dW accumulators, reduced once per program.
   - `scan_*`: per-column reverse row scan.

   `select_bwd_impl` checks each variant against sr54's kernel and benches it at every conv width at startup.

Files:
- `test_sconv_bwd_interp.py`: CPU interpreter equivalence tests.
- `aot_ptxas_regs.py`: offline sm_90 register and spill check.
