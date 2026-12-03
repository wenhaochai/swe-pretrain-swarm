# Fresh-repository replication of the data_ref window comparison
Builds-on: sr-51/dataref-window-transfer@73484a10f and sr-51/dataref-v1-window15@60c2e288e

Does the raw-count window rule still improve pooled held-TRAIN argument BPB after replacing both the fit and evaluation repositories? Freeze before fitting: exclude all repo keys in the original 96-session fit or 48-session evaluation set. For the new CPU fit take the first 96 distinct remaining repositories in TRAIN source order, one session each. For evaluation take 48 globally singleton TRAIN repos outside all those sets, ranked by keyed BLAKE2b (`sr51-dataref-disjoint-window-replication-v1`). No quality or text-content selection. Subset construction, tokens, manifests and weights stay in scratch; none is part of an official recipe.

Four fresh fits, seeds 8/9, same steps (128), context/batch (256/2), D64/V512, extra off, stock/selector flags and paired scoring as the pinned transfer study. Within-pair tokenizer parity and roundtrip required. Same 16-position cap and pooled byte denominator, fresh held text. Report seed deltas, repo wins and joint repo bootstrap interval; replication passes only with two strictly negative deltas. Changing both datasets, including the number of distinct fit repos, precludes attribution of a difference between studies to either set alone. No development tuning or dev-quality claim; staged 900s archive remains unchanged.

## Result: both seed comparisons replicated on disjoint repositories

| Seed | Stock | Selector | Delta | Repos improved |
|---|---:|---:|---:|---:|
| 8 | 3.965024 | 3.820427 | −0.144597 | 37/48 |
| 9 | 4.039315 | 3.948144 | −0.091171 | 32/48 |

Mean pooled held-TRAIN argument BPB delta −0.117884; conditional 95% paired-repository bootstrap interval [−0.177462,−0.060796]. All four 128-update fits completed. Each seed scored 768 sampled argument targets representing 945928 bytes. The sign replicated on both seeds after replacing both fit and score repositories. This supports testing the unchanged candidate officially but does not measure production planning cost or dev quality.
