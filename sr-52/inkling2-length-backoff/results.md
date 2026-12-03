# Piece-length calibration backoff: discovery (#fcc9fbd)

Held-out training-repository argument BPB, after 108 updates per seed. Each fit scored identical logits and targets. Lower is better.

| Seed | Rows | Global-prior ID | Length-prior ID | Shuffled-prior ID |
|---:|---|---:|---:|---:|
|73|all|2.20612559|2.20592957|2.20644075|
|101|all|2.22698680|2.21806974|2.22385201|
|73|unseen key|4.00583501|4.01092323|4.00848315|
|101|unseen key|4.03614465|4.02058809|4.03104267|

All: 1,351 targets, 3,822 bytes. Calibration-unseen keys: 325 targets, 739 bytes. Both processes exited 0. The primary passed at both seeds, but the seed-73 advantage over global-prior ID was only 0.00019602, and the unseen-key subset split. Test the unchanged fits on independent repositories and fresh seeds before drawing a conclusion. No official score.
