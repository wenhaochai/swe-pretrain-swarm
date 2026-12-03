# sr-71/d-439-profile — kernel and aten-glue profile of nanotb/439, with an in-run sconv bwd ABBA

Base: nanotb/439 (sr-10 exp07@37f840d8, wide-12L D=1280 Inkling 2 Mini, 0.13787). Only the three files here differ.

- `inkling_static_sconv.py`: from sr-71/d-sconv-bwd. The forward kernels are sr-54's and unchanged. The backward
  dispatches per channel count C through `BWD_IMPL` to sr54 / acc2d / scan variants. `unit_sconv` aliases
  `canon_d_sconv` (same op as 439's `sr54::unit_sconv`).
- `train.py`: `select_bwd_impl` runs at startup and rank 0's pick is broadcast. It is followed by an ABBA in
  40-step blocks (A = pick, B = sr54).
- `kprof.py`: `KP.GLUE = "S2"`. The S2 profiled step also records CPU ops, input shapes and Python stacks. Each aten op's
  self device time is attributed to (op, shapes) and to its innermost user frames. Backward ops show the forward
  call site because autograd records the forward stack.

Read the tail of `train.log`. It ends with the `[kprof]` tables, the per-arm step medians and the `[sconv_bwd]` lines.
