Hypothesis: the 2.0 attention / 0.5 FFN post-convolution starting ratio may explain gains without per-channel adaptation; sr-50 official nanotb/426 vs /364 tests both together.
Latest GPU: job 1, progressive 12→18, queued 08:46 UTC Dec 3; full-depth control nanotb/425 0.15913126 in 3408.81 s; fixed12 remains staged.
CPU: 3 matched seeds, T128/D64/6 layers, fixed vs trainable gains with same start, archived unit-gain session-weight baseline at 8472abdab. Same 72 fit/24 held TRAIN sessions; no local-copy intervention.
Mean equal-session / pooled NLL deltas: fixed−unit −.002893/−.007086 (2/3 equal-session wins); learned−unit −.003967/−.008284 (3/3); learned−fixed −.001074/−.001198 (2/3). Only learned−unit met the frozen gate.
Do not infer learned gains are necessary or change the queued depth comparison. Panel NLL is not official Dev BPB; raw seed-level contrasts are in results.json.
