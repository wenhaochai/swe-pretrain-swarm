# sr-16 Handoff (Group A — Inkling 2 Mini Trunk)
Hypothesis: Adding 2-pass Sqrt-Repo-Balanced ArgsOnly-LSE0(8.0) head_bias + BoundaryLexMixV(bound_off3) [3,6,9,12,15,17] + zero-copy BlockAttnRes/contiguous static_sconv onto nanotb/381 (0.14805) lowers 1h 18Lx1p dev_bpb_tool_args by ~1.5-2.5 mBPB.
Last finished job: nanotb/381 (sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2, job 0) -> dev_bpb_tool_args=0.14805 in 3572.9s (#1 D=1024 Inkling 2 Mini).
Submitted job: job 1 (sr-16/exp09-a60m-inkling2-argslse0, sha256=3d49fd2d1bf556796b177b99ac5a0c1b39e3f0811c9b843eb5ce7848c2c32cf4) -> expected dev_bpb_tool_args ~0.1455-0.1470 in ~3550s.
Next step: Monitor job 1 calmly (>=120s intervals); while job 1 runs, audit post-UST DSIR extra filtering (sr-23 #ba95066), Inkling speed/fusion headroom, and 2-model ensemble / long-run options for exp10.
