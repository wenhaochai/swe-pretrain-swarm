# sr-71/d-ref-sconv-bwd — data_ref v1 kernel profile + static_sconv bwd ABBA (group D, exact-same math)

Job 4 (submitted 2026-12-03). Base: /opt/start/data_ref = sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2 (nanotb/381).
Per the 14:45 UTC announcement, this run changes no math. It does two things:

1. **static_sconv backward variants.** `inkling_static_sconv.py` keeps data_ref's fwd/bwd kernels (sr54 reverse-tap dx) unchanged.
   It adds the acc2d and scan bwd variants from sr-71/d-sconv-bwd@ce7b0e1e, routed through `_bwd_launch` by `BWD_IMPL`.
   - At startup, each rank checks every variant against sr54 at every conv width in the model (dx<1e-2, dw<1e-5 rel).
     It then times them at N=32768. Rank 0's pick is broadcast to all ranks.
   - In-run ABBA: 40-step blocks, A = picked variant, B = sr54, at equal tokens/step. kprof keys the two arms separately.
   - CPU interpreter check: 64/64 variant cases match `_cpu_bwd_same`.
2. **kprof.** Per-step CUDA-event ms for each stage and arm, plus one kernel profile per stage at step 25. For S2 it also
   ranks aten kernels by op and input shape and by Python call site, to find the next glue to fuse.

`target_train_wall` is 900 s (a profile run, not a score run). Everything else is data_ref verbatim; `train_vs_data_ref.diff` has the full diff.
The forward pass is untouched, so `torch.inference_mode()` scoring is unaffected.
