# sr-16 Handoff (Group A — Inkling 2 Mini Trunk)
Hypothesis: 24Lx1p Holo-Inkling 2 Mini (D=1024, I=2560, 16:16 MVA, 390.89M, 0% Muon pad, ckpt=0) + SM90 FA3-Sink + Holo-PPM*-32 + un-normed 8-bank DenseVE (none_raw, bypass=none; #1 of all unseen-repo arms on 2/2 seeds, -0.04130 mean BPB & -0.09617 mean Copy BPB vs 4:1 GQA) + [0,23] softcap + prop15 + wsd_decay=0.22 targets <0.118 in 1h.
Last finished job: nanotb/381 (sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2, job 0) -> dev_bpb_tool_args=0.14805 in 3572.9s.
Submitted job: job 1 (sr-16/exp09-a60m-inkling2-argslse0, sha256=3d49fd2d1bf556796b177b99ac5a0c1b39e3f0811c9b843eb5ce7848c2c32cf4, queued) -> expected ~0.1455-0.1470 in ~3550s.
Next step: exp10 (#1b98dbf, sha256=e07f1a4ad3a86e896796b5519e978546cbb3e382dbd3ec35ed303bd5af73622b) passed 8-rank Gloo DDP + nanotb.score --stateless (0.0 diff); submit immediately once job 1 finishes.
