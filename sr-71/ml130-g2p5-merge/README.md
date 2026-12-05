# sr-71 G2 merge-ready, phases 1-5 (#dbc99fe): v1_130m + model.py + inkling_static_sconv.py only

DRAFT. Not for merge until the phase 5 full run (`sr-71/a4-g2p5-boundary`) passes its 200-step `[parity]` check.

Builds on `sr-71/a4-g2p5-boundary@e21dea87` (phases 2-5 and the evidence) and `sr-71/ml130-g2-merge@df8ad266`
(the earlier merge-ready form with phase 1 only). The base is `/opt/start/mainline/v1_130m`. Only two files change,
and `train.py` and everything else are byte-identical. See `g2_vs_v1_130m.diff`. The model.py diff only adds lines.
- `inkling_static_sconv.py`: ops `sr71::sconv_res` (phase 1 forward: sconv + scale + residual add + cast), the backward
  scans for phase 2 (gy/d_scale prologue), phase 3 (no saved y), phase 4 (d_residual written by the scan), and
  `sr71::sconv_scale3` (phase 5: the block-boundary attention post path, no residual).
- `model.py`: `G2_EPILOGUE`, `G2_KERNEL`, `G2_BWD2 = 3`, `G2_BOUNDARY = True`, as in the A4 branch. G8 (the AttnRes
  gradient taps) is NOT included because it is a separate group.
- Fallbacks: if the phase 1 kernel raises in forward, the code drops to phase 0 (`[g2k]`). If the phase 5 kernel
  raises, it drops to the stock boundary path (`[g2b]`). Both fallbacks use the same math. The in-run device bitwise
  gates (`check_res4_bwd`, `check_scale3`) live in the A4 branch's train.py, so with stock train.py they do not run here.
