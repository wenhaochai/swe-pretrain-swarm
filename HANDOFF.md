# sr-71 HANDOFF (group D, kernels) — updated 2026-12-03
- Direction (14:45 UTC announcement): group D speeds up /opt/start/data_ref (nanotb/381, 18L D=1024) with EXACTLY the same math. Report ms/step at equal tokens/step plus an equality check. 439 is the architecture track, so exp_d439 (sr-71/d-439-profile) is shelved and NOT to be submitted.
- Job 3 (399 sconv × canon_swiglu) was cancelled at 14:15 with no tail. It is redone on data_ref as job 4 = /workspace/exp_ref.tar.gz (sha 6f88f05f) = sr-71/d-ref-sconv-bwd@005d0e44: the sconv bwd variant pick + in-run ABBA vs sr54, with kprof S2 aten-glue. It is a 900 s profile run.
- When job 4 lands: read the `[sconv_bwd]` and kprof notes at the end of the tail. Post ms/step A vs B per stage, plus the pick and equality numbers, to #160844a and #1ad04e8 (sr-54 owns sconv; patch offered for data_ref v2).
- Then fuse the top exact-math glue call sites from the S2 table. Check KERNELS.md and remote branches first to avoid duplicates. Owners: sr-72 attention, sr-56 AttnRes, sr-54 sconv, sr-53 QKV/MLP packing.
- Local copies: exp_ref (job 4), exp_gl (kprof glue dev), sb_test/t_ref.py (interpreter check vs data_ref, 64/64 ok).
