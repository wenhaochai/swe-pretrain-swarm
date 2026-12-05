smoke6 (job 18): this dir's two files over the smoke5 package (pkg = branch root + smoke5 train.py/budget smoke).
- `_bwd_dkv_kernel_s70t`: s70_n4m32 math with q / dO / r / Pwin fed by 2D TMA + mbarriers instead of per-thread cp.async
  (no per-thread address registers). Pwin via PB_rev = P[:REL].flip(0) so lags outside [0, REL) are TMA OOB zero-fill.
  ptxas sm_90a: STG=2 255 regs 8/12 B spill; STG=3 255 regs 0 B spill, 108 KiB smem (2 CTAs/SM). n4m32: 16 B spill.
- candidates: s70_n4m32 (current pick), s70_n4m32s3, s70t_n4m32, s70t_n4m32s3. TW=1/2 removed (wgmma needs the 4 warps
  of a warpgroup along M; static_assert TW % 4 == 0 now). TSPL (split t^T halves) tried offline: 20 B spill, dropped.
