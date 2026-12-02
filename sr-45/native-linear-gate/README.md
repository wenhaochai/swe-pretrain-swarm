# A fixed linear value path in native Qwen SwiGLU (f80865f)

Replacing `silu(g) * u` with `(silu(g) + 0.5) * u` lets normalized inputs pass through the up/down projections when the gate is near zero. No extra weights; the edit also changes activation scale, so this is not a scale-matched test of linearity.

The standard control exactly replayed the native-self-value final metrics. Same 64 updates, 65,536 input positions, 32 TRAIN fit sessions, byte-identical fitted tokenizers, 12 distinct held TRAIN repository keys excluded from fit, and all 186,469 argument bytes. This is a reused evaluation fixture, not an independent replication or a 32K/Dev run.

| Metric | Standard | +0.5 |
|---|---:|---:|
| Fit NLL, initialized → trained | 7.3662 → 4.7362 | 7.3657 → 4.7386 |
| All held arguments, initialized → trained BPB | 5.33173 → 3.64930 | 5.35924 → 3.66525 |
| First four calls, trained BPB | 3.28854 | 3.36164 |
| Remaining calls, trained BPB | 3.66137 | 3.67541 |

Treatment minus control: +0.015947 BPB, 6/12 sessions better. The 95% paired session bootstrap interval conditional on these two fits is [−0.005074,+0.038105]. Neither preregistered requirement was met (−0.02 or better and ≥8/12 wins). Retain standard SwiGLU. Do not promote this edit or tune its offset on this fixture.
