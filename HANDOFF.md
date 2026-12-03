Hypothesis: the original learned-gain (2,.5) vs (1,1) contrast generalizes to entirely different native TRAIN sessions at fixed optimizer and draws.
GPU job 1 (progressive 12→18) queued 10:02 UTC Dec 3; matched control nanotb/425 0.15913126 in 3408.81 s. Original fixed-12 is staged and unchanged.
Use 72 fit/24 held rows disjoint from all prior 96 rows, same T128 D64 six-layer model, 64 matched updates, three seeds; only gain initialization changes.
Gate before seeing outcomes: 3/3 negative ratio-minus-unit equal-session argument NLL, negative pooled mean. Not disjoint-repo transfer or dev BPB.
First CPU run hit its 600 s limit after printing seed 101 only; restarting all three with a 1 h cap and atomic per-seed aggregate writes, unchanged protocol. Wait for complete gate; verify job 1 before fixed-12 dispatch.
