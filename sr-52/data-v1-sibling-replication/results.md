# The within-task sibling sampling result repeated on different repositories

All 96 discovery repositories were excluded. Four scratch fits shared 64 new training repositories and the same 32 new evaluation repositories (128 windows, 6,997 tagged targets, 16,975 bytes). A fresh tokenizer was fitted only on training repos. Within seed, each comparison changed attempt identity only, holding task, outcome label, window slot, initialization and update count fixed.

| Seed | Stock odds 0.22 BPB | Odds 0.50 BPB | Δ BPB | Equal-repo Δ BPB | Slots changed / 432 |
|---:|---:|---:|---:|---:|---:|
| 83 | 3.13697109 | 3.13155686 | −0.00541423 | −0.01215652 | 67 |
| 149 | 3.14982899 | 3.10626907 | −0.04355992 | −0.04479469 | 73 |

Mean paired change −0.02448707 BPB: both signs negative and mean below the preregistered −0.005. The prior panel's mean was −0.04403226, so the effect size was not constant. Equal-repo weighting was descriptive, not a gate. These are narrow-model TRAIN-repository results. The prepared v1 production treatment changes inclusion probabilities under clipping, not the paired scratch draws; only its sampling distribution has been audited. A matched official 15-minute run still has to test BPB.
