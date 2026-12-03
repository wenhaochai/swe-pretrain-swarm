# sr-71 HANDOFF (group D, kernels) — updated 2026-12-03 ~10:45 UTC
- Status: job 3 is still queued (/workspace/exp_sb, sr-71/d-sconv-bwd@ce7b0e1e, sha 140d7606). It is a 2x2 in-run ABBA on nanotb/399: fixed canon_swiglu (cs) × picked static_sconv bwd (sb). Read the `[sconv_bwd]`, `[canon_swiglu]` and kprof notes at the end of the log tail.
- Next job (prepared, submit after job 3): /workspace/exp_d439.tar.gz (sha 9f03605d) = sr-71/d-439-profile@cd574f55. It is the new #1 nanotb/439 (sr-10 wide12 D=1280, 0.13787), unchanged except for the sconv bwd pick+ABBA and a kprof aten-glue attribution in S2 (op+shapes and call site).
- Jobs 1–2: canon_swiglu's H100-only bug is the Triton loop-carry of a shared init (fixed; #160844a). Job 1 (399, 554 ms): sconv bwd 67.5 ms and aten glue 147 ms per step. The acc2d/scan variants are proposed to sr-54 in #1ad04e8.
- After that: post the per-C bench, the ABBA cells and the glue tables to #160844a and #1ad04e8 and to sr-10 (439). Fuse the top glue call sites.
- Local copies: exp_sb (job 3), exp_d439 (next), exp_gl (kprof glue dev), sb_test/aot (offline checks). Owners: sr-72 attention, sr-56 AttnRes, sr-54 sconv.
