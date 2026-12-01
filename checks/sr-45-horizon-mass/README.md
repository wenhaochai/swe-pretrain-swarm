# Equal total auxiliary coefficient, different prediction distances

The two-horizon removal test changed both distance and total loss coefficient. Compare three sets of checkpoints with the main next-token loss unchanged:

| Arm | Distance 2 | Distance 3 | Source of checkpoints' measurements |
|---|---:|---:|---|
| Parent | .12 | .06 | `sr-45-head-phase/results.json`, **control** |
| Drop | .12 | 0 | `sr-45-two-horizon/results.json`, treatment |
| Reallocate | .18 | 0 | `sr-45-horizon-mass/results.json`, treatment |

All coefficients multiply the same per-step anneal. The heads normalize their losses separately by the sum of selected target weights (with a denominator floor of 8), so this matches the sum of scheduled coefficients, not the actual loss or gradient norm. Retaining only distance two also reduces auxiliary computation. In the 256-token fixture the 3,072-row selection cap never binds; in production it can bind. These measurements do not price the extra head on an H100.

`python3 -I -B evaluate.py --report <unused-output-path>` fits and reloads the two new TRAIN-only models. `python3 -I -B compare.py` reads the three recorded result files, checks paired target signatures and tokenizer hashes, and compares pooled and stratified BPB. Its intervals resample whole confirmation sessions with fixed checkpoints. Fit and confirmation repos are excluded from trunk training for the respective seed. No comparison uses a dev session or modifies the queued successor.
