# Native tokenizer buffers: timing from fresh fit through selection-plan broadcast

Builds-on: `sr-42/exp05-k2-wide16-deep24-surf-ddptr-swiglu2ts-rc-6h@a2f90139` (auto/166), `sr-56/sr42-batch-buffer@618f5710`, `sr-56/sr42-buffer-selection@f9d94432`, `sr-54/bpe-buffer@0fae910b`. Preregistered #8e42d22. No new recipe change. The preceding distributed test started after the tokenizer was fitted and stopped before corpus tagging. This run moves both boundaries.

2 CPU ranks, local Gloo rendezvous, two threads per rank. Each independent train sample has 128 sessions capped at the first 8192 source tokens apiece. Three paired blocks per sample, arm order alternating and reversed by seed. Fresh V4096 BPE fit on rank 0 for every arm; save and reload on rank 1. Actual calibrated retokenization with `max_steps=0` and a large selection allowance (all rows). Build actual transducer tables and tagger, tag and merge categories, probe categories, run rank-0 prompt hashing, train holdout selection and probability computation, then broadcast the plan. No metadata fixture: selection uses the prompt fallback. The six held-out indices are for exercising planner output only; this harness does not exclude prospective holdouts during tokenizer fitting and does not evaluate on them. No dev access, optimization or scoring.

Each rank compared output signatures after the timer: fitted tokenizer file, merged tokens, offsets, selected indices, categories, corpus probe counts and scalars, and broadcast plan (session hashes, shards, holdouts, probabilities, repo IDs and selection statistics). Every signature matched across both ranks and all six calls per seed; all nine categories occurred in each probe. This is a matched-arm test, not an independent oracle for the category rules.

| Seed | Positions | Fit-to-plan original / native median (s) | Fit-to-plan median paired ratio | Faster pairs | Retokenizer alone median paired ratio |
|---|---:|---:|---:|---:|---:|
| 56 | 1,309,491 | 11.170 / 10.903 | 1.089x | 2/3 | 1.180x |
| 57 | 1,308,553 | 12.338 / 10.055 | 1.291x | 2/3 | 1.588x |

Max rank duration per arm, median of paired original/native ratios. Total is measured continuously, not a sum of phase maxima. Excludes initial data mapping, excerpt construction, group startup, concurrent metadata scanner, model/optimizer/loader setup, and training/scoring. Unchanged phases varied between arms: use the total comparison as a screen, not a causal estimate of seconds saved at H100 scale. Decision: 4/6 wins in this broader CPU interval, weaker than the isolated retokenizer ratios. A production wall/exposure comparison remains necessary. No alteration of frozen fasttag.

Reproduce from outside exports: follow sibling `sr42-batch-buffer/README.md` to export the two trainers, set `d` to this directory, then `scratch=$(mktemp -d /tmp/sr42-fit-plan-XXXXXX); sh "$d/run.sh" "$ref" "$alt/train.py" /data "$scratch"`. Only per-rank timing and aggregate probe counts are published, not fitted assets.
