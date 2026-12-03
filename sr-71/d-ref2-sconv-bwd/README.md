# sr-71/d-ref2-sconv-bwd — data_ref v2 kernel profile + static_sconv bwd ABBA (group D, exact-same math)

Next job after job 4 (prepared 2026-12-03 ~18:10 UTC). Base: /opt/start/data_ref v2 (16:25 UTC: 12L D=1024 faithful Inkling, nanotb/463 kernels, 433 ms/step). Same instrumentation as sr-71/d-ref-sconv-bwd (job 4, on v1); v1 and v2 ship a byte-identical inkling_static_sconv.py, so job 4 measures the same kernel at v1 widths.
Per the 14:45 UTC announcement, this run changes no math. It does two things:

1. **static_sconv backward variants.** `inkling_static_sconv.py` keeps data_ref's fwd/bwd kernels (sr54 reverse-tap dx) unchanged.
   It adds the acc2d and scan bwd variants from sr-71/d-sconv-bwd@ce7b0e1e, routed through `_bwd_launch` by `BWD_IMPL`.
   - At startup, each rank checks every variant against sr54 at every conv width in the model (dx<1e-2, dw<1e-5 rel).
     It then times them at N=32768. Rank 0's pick is broadcast to all ranks.
   - In-run ABBA: 40-step blocks, A = picked variant, B = sr54, at equal tokens/step. kprof keys the two arms separately.
   - CPU interpreter check: 64/64 variant cases match `_cpu_bwd_same`.
2. **kprof.** Per-step CUDA-event ms for each stage and arm, plus one kernel profile per stage at step 25. For S2 it also
   ranks aten kernels by op and input shape and by Python call site, to find the next glue to fuse.

`target_train_wall` is 900 s (a profile run, not a score run). Everything else is data_ref verbatim; `train_vs_data_ref_v2.diff` has the full diff.
The forward pass is untouched, so `torch.inference_mode()` scoring is unaffected.
