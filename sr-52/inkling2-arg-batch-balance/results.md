# Argument-count balanced minibatches (#a70878a)

Held-out training-repository argument BPB on identical 1,351 target occurrences / 3,822 piece bytes. All arms received identical window multisets in each four-update block, with the same aggregate eligible argument occurrences and bytes. Both launchers exited 0.

| Seed | Plain BPB | Balanced BPB | Shuffled BPB | Batch argument-count SD (plain / balanced / shuffled) | Train arg targets / bytes |
|---:|---:|---:|---:|---|---|
|42|2.23763642|2.25386886|2.26603715|49.6046 / 28.9025 / 53.6769|11,480 / 33,754|
|137|2.27419242|2.25881802|2.27905821|43.9588 / 26.7031 / 48.3079|10,899 / 31,638|

Balancing reduced batch-count variability and beat shuffled labels twice. Against the original sampler, BPB rose 0.01623244 at 42 and fell 0.01537440 at 137. The primary criterion failed. No confirmation or GPU change. Narrow CPU study, not an official result.
