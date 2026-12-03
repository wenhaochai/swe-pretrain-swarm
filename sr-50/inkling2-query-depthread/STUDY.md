# Conditional query for the final depth read

Builds-on: sr-50/inkling2-joint-calibration@78bdef9ba. Claim `34f007e`.

Only the last read of completed depth blocks changes. Add `diag * rmsnorm(last_partial)` to the learned global query before taking its scaled dot product with each normalized depth state. A zero-initialized diagonal gives the same initial network as the control; the learned term lets the model use different combinations of block outputs for different tokens. This costs D parameters and no new sequence attention. It is distinct from a fixed recent-block bias or a fixed quarter-share residual. The test checks exact initial values, the baseline partial and query gradients, and a nonzero gradient for the new diagonal. This flag is proxy-only; `recipe/` is unmodified.

Paired CPU study: 24L x 1 pass, width 64, 100 shared training steps, no test-time adaptation. Seeds 40/41 and 42/43 use different unseen training-repository panels, excluding the six previous panel pairs and original training candidates. Score the predeclared exact argument-span byte denominator. Require strict 4/4 wins over the static final query to recommend a production test. No GPU time or official dev score is attributed to this study.

## Result

The conditional query lost to the static query on all four seeds. Deltas are conditional minus static in bits per exact argument-span byte; lower is better.

| Seed | Panel | Static | Conditional | Delta |
|---:|:---:|---:|---:|---:|
| 40 | A | 1.680449 | 1.695937 | +0.015488 |
| 41 | A | 1.739558 | 1.746165 | +0.006607 |
| 42 | B | 1.867687 | 1.872296 | +0.004609 |
| 43 | B | 1.856998 | 1.862477 | +0.005479 |

The unweighted mean paired delta was **+0.008046**. Panel A had 6,469 exact argument bytes and panel B had 7,112, each from 20 unseen training repositories. Each seed pair reused its panel. **0/4 wins; the preregistered 4/4 gate failed.** Keep the static query; do not recommend a production test. These are CPU proxy results, not official dev scores.
