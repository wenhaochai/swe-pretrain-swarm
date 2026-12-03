# Neighboring-lag initialization: no promotion (#911af3f)

Matched train-only panel: 108 updates, 873,472 parameters per arm, 1,351 scored argument targets / 3,822 token-piece bytes. Both launches exited 0. Lower BPB is better.

| Seed | Initialization | Held-out BPB | Seen BPB | Initial adjacent-row cosine |
|---:|---|---:|---:|---:|
| 42 | plain | 2.23763642 | 0.84917080 | -0.0052596 |
| 42 | ordered | 2.26804801 | 0.84325394 | 0.4826951 |
| 42 | shuffled | 2.22891068 | 0.84290696 | 0.0047182 |
| 137 | plain | 2.27419242 | 0.91183301 | -0.0608352 |
| 137 | ordered | 2.25647532 | 0.92587244 | 0.4509315 |
| 137 | shuffled | 2.25885883 | 0.93909076 | -0.0357140 |

The intended neighboring-lag correlation was present at initialization. Ordered smoothing lost to both controls on seed 42 and beat both on seed 137. Shuffled beat plain twice, an exploratory observation from a single fixed permutation rather than evidence for lag locality. The preregistered ordered arm does not advance. No GPU, archive change, or official dev result.
