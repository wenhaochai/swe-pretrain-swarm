# Conditional query for the final depth read

Builds-on: sr-50/inkling2-joint-calibration@78bdef9ba. Claim `34f007e`.

Only the last read of completed depth blocks changes. Add `diag * rmsnorm(last_partial)` to the learned global query before taking its scaled dot product with each normalized depth state. A zero-initialized diagonal gives the same initial network as the control; the learned term lets the model use different combinations of block outputs for different tokens. This costs D parameters and no new sequence attention. It is distinct from a fixed recent-block bias or a fixed quarter-share residual. The test checks exact initial values, the baseline partial and query gradients, and a nonzero gradient for the new diagonal. This flag is proxy-only; `recipe/` is unmodified.

Paired CPU study: 24L x 1 pass, width 64, 100 shared training steps, no test-time adaptation. Seeds 40/41 and 42/43 use different unseen training-repository panels, excluding the six previous panel pairs and original training candidates. Score the predeclared exact argument-span byte denominator. Require strict 4/4 wins over the static final query to recommend a production test. No GPU time or official dev score is attributed to this study.
