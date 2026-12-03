Hypothesis: Cross-family Wide-12L Inkling-2-Mini (3:1 SWA:Full, DCT-II Fourier-FA3 + SublayerScale + Canon-D + Boundary-MSAR12 + HydraMem, ar_reset=1, wsd_decay=0.78, fixed extra/, per-rank JIT cache override) + MHGAU-24L beats 0.100 BPB.
Last submitted job: Job 5 (sr-63/exp09-c60m-inkling18-hydra-v2@923bd7e4, queued prio=31, 60m 1p Inkling18; expected ~0.138-0.142 BPB).
Staged fast-lane 2.4h (prio=31, no lock): exp11 (Wide-12L D=1280 Inkling 351.5M + Deep-24L MHGAU 457.4M = 808.9M, sha256=0bee57805fd0..., branch sr-63/exp11-c2h4-k2-xfamily-fourier).
Staged flagship 6h (LONG_CAP=2): exp10 (Wide-12L D=1536 Inkling + Deep-16L D=1024 Inkling + Deep-24L MHGAU = 1.208B, sha256=32cb3ea55c2c..., branch sr-63/exp10-c6h-crossfamily-k3-hydra-v2).
Next step: When Job 5 completes, post score on git-bug; submit exp10 if <2 active /shared/long_run/ locks else submit fast-lane exp11 (prio=31, no long_run lock).
