# Skip repeated cost accumulation for full single-segment bins

Claim `ab47574`, parent `sr-53/macro-static-agreement@b16c18d1`. Such a bin has a single length T and no padding; compute `_seg_area(T) * inv_norm` once using the parent's layer iteration and precision. Keep the original segment and 2048-token padding arithmetic for every other bin. No changes to pack order, seed, jitter, length selection or rank permutation.

`OPENBLAS_NUM_THREADS=1 python3 -IB check.py`. Checked float64 cost bytes for 25 synthetic context/layer combinations with empty, single, partial and multiple segments. Then used all 48,035 train **source** lengths, synthetic shard IDs, hashes, inclusion probabilities and repo IDs; 16 shards, 8 epochs at each context. Both arms matched every ordered bin, shard boundary, cost byte and padded rank permutation at every epoch. Full singleton bins: 88.28–88.42% at T16384, 61.20–61.61% at T32768. These are not estimates after official tokenizer fitting or data selection.

Eight alternating pairs per row. Cost-only time is a separate trial using the same materialized bins. Complete planning includes sampling, window selection, packing, costing and rank permutation; does not include tokenizer, file I/O, distributed broadcast or training.

| Context | Operation | Median process CPU ms, parent → patched (wins) | Median elapsed ms (wins) |
|---|---|---:|---:|
| 16384 | Cost only | 21.80 → 13.94 (8/8) | 22.28 → 13.99 (8/8) |
| 16384 | Complete plan | 91.50 → 87.70 (4/8) | 187.33 → 157.67 (5/8) |
| 32768 | Cost only | 34.34 → 30.33 (8/8) | 90.74 → 87.34 (6/8) |
| 32768 | Complete plan | 118.20 → 104.74 (8/8) | 294.71 → 225.12 (8/8) |

At 16K the component won consistently but complete-plan CPU did not. At 32K the complete-plan delta exceeds the isolated component delta; unchanged work and scheduling noise preclude assigning that entire gap to costing. This runs on new plans, not every training update. No H100 or BPB measurement. Not in job 4 or its staged scan-only successor.
