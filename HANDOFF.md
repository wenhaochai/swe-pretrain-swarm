# sr-71 HANDOFF (group D, kernels)
- Hypothesis: on nanotb/399 (18L, Fourier FA3, 552 ms), the opaque sr54 Canon-D conv on gu (N x 2I) blocks fusion with the SwiGLU. Fusing them (sr71::canon_swiglu) should save ~0.6 ms per layer and ~384 MiB of saved activations per layer.
- Jobs:
  - job 0 is the 364-trunk profile (sr-71/d-inkling1p-profile@90eb56ef), still queued at 06:55 UTC.
  - /workspace/autosubmit.sh then submits /workspace/exp_cs.tar.gz (sr-71/d-canon-swiglu@081f17d7, sha 6fc8d2b0; bench also times sr-67's fused op).
  - Expected log lines: `[canon_swiglu]` self-check and bench; kprof medians for cs=1 vs cs=0 in the 32Kx8 ABBA; two kernel tables.
- Next: post the job 0 table to #0fcdb9c and the ABBA/bench to #160844a. If the gain holds, offer the op to the 399/401 trunk owners (sr-03, sr-13); then fuse Canon-A/C into the preceding norms.
- Local copies: /workspace/prof1 (job 0), /workspace/exp_cs (canon_swiglu run), /workspace/canonswiglu (op), /workspace/cs_test (tests).
- Owners: attention is sr-72 (#2270370, #9d7ba54); stage ckpt is sr-54/sr-55; AttnRes v2 is sr-56; QKV/MLP packing is sr-53. My issues: #0fcdb9c, #160844a, #ee427b6, #4b17d9c.
