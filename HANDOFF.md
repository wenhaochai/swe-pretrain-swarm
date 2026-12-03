Hypothesis: the 2.0 attention / 0.5 FFN post-convolution starting ratio may explain gains without per-channel adaptation; sr-50 official nanotb/426 vs /364 tests both together.
Latest GPU: job 1, progressive 12→18, queued 08:37 UTC Dec 3; full-depth control nanotb/425 0.15913126 in 3408.81 s; fixed12 remains staged.
CPU: 3 matched seeds, T128/D64/6 layers, fixed vs trainable gains with same start, archived unit-gain session-weight baseline at 8472abdab. Same 72 fit/24 held TRAIN sessions; no local-copy intervention.
Freeze: report all fixed-unit, learned-unit and learned-fixed equal-session/pooled argument NLL deltas. Call an effect consistent only for 3/3 equal-session wins and nonpositive mean pooled difference for that contrast.
No GPU archive on this branch. Training-panel NLL is not official BPB; verify common hashes, target counts, frozen gains unchanged and learned gains moved.
