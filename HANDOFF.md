Hypothesis: a frozen scale keyed by the current input ID can improve over global calibration without scanning scoring logits (#87df2fd).
Recipe: sr-52/inkling2-sysmacro-idcal@6162d622; train-only, clocked 31-point fit, 64 global pseudo-targets, pre-head scale, no adaptation.
CPU result #72b7eca (prereg #ce57235): Gloo/dense agreement; real train smoke took identity, synthetic fit/reload passed; BF16 pre/post are not identical.
Last submission on this branch: none. No GPU, dev access, timing guarantee, or production quality result.
Decision: parked. The next official job remains plain macro; do not bundle calibration.
