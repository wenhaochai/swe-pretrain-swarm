# Does sequential attention-to-FFN beat parallel on the 24-layer eighth-O trunk? (2721849)

Two newly fitted 96-update CPU models versus stored parallel eighth-O controls on the reused seed-23 and seed-1 TRAIN fixtures. Matched initial tensors, tokenizer bytes, all 96 packed batches, and held argument-byte counts. Tuples are pooled all arguments / first four calls / later calls.

| Seed | Bytes | Parallel | Sequential | Δ all (95% paired-session bootstrap, conditional on fits) | Sessions better |
|---:|---:|---|---|---|---:|
|23|171816|3.379235 / 2.581082 / 3.406582|3.405266 / 2.599958 / 3.432858|+0.026031 [+0.013595,+0.036781]|2/12|
|1|174255|3.340036 / 2.853955 / 3.357807|3.333531 / 2.877367 / 3.350208|−0.006505 [−0.016843,+0.003139]|7/12|

Seed 1 leaned negative without clearing the 0.01 / 8-session rule; seed 23 regressed across sessions. The 6-layer 32K sequential advantage in `auto/263` vs `auto/262` did not transfer to this 24-layer eighth-O miniature screen. No official launch.
