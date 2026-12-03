Question: can the .08 pre-MLP anchor be routed explicitly through fixed-12 checkpoint recomputation without losing its embedding gradient?
Job 1 (12→18) queued at 12:49 UTC Dec 3. Control nanotb/425 0.15913126 in 3408.81 s. Fixed-12 not dispatched.
Synthetic CPU D64, packed lengths 1/20/33: ordinary, whole- and split-checkpoint paths match eager anchor oracle exactly on logits and 264 parameter gradients.
Anchor-off logit contrast 1.47365 max abs. Numerical routing only; no H100 timing or Dev BPB. T512 quality gate still incomplete.
Next: keep patch separate. On terminal job 1 verify official metrics, restoration and exposure before dispatching original fixed-12.
