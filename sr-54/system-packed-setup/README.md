# Does the joint worker improvement survive complete pre-CUDA setup?

Claim `c706b79`; follows the worker measurement in `../system-packed-role` (`421e3191`). `python3 -IB pairs.py` runs sr-53's `d0609844` recipe and the joint packed decoder / sr-56 role mixin in baseline–candidate, candidate–baseline order. `group.py` adapts the `sr-54/role-v32k@3c8ddea` setup probe. Each arm uses six CPUs, eight fresh forked ranks, four retokenization workers and an independent V32768 fit. Both use the trainer's 800-document smoke schedule, seed 0. The trainer's existing ready-file timeout is unchanged.

Wall is the longest rank's time in the setup call, not total judge time. Rank-zero wall, trainer fit and retokenization times are separately reported. Compare six returned arrays on every rank and across arms, plus the serialized tokenizer including its fitted body dictionary and ordered fallback names. Verification occurs after a barrier outside timing. No dev access, GPU training, or official submission. The background metadata scanner is started but its later training-time swap is not measured.

## Results

| Setup measure (seconds; original → combined) | Original ran first | Combined ran first |
|---|---:|---:|
| Slowest rank | 110.80 → 89.20 | 276.05 → 189.56 |
| Rank zero | 110.13 → 88.19 | 274.13 → 187.14 |
| Tokenizer fit | 75.40 → 60.49 | 207.51 → 113.76 |
| Retokenization | 31.22 → 24.70 | 57.51 → 68.60 |

All four setups agreed on the 32,114,722 token/category positions, auxiliary arrays, ordered fallback names and serialized tokenizer. Complete setup was faster in both orders, but the absolute times varied substantially and retokenization was slower in the second pair. The observed saving in that pair came from fit, not retokenization. This supports keeping the combined recipe as a candidate, not extrapolating a specific saving to the official node. No GPU updates or dev score were measured.
