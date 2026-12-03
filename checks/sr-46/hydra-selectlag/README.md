# Which previous byte matters to the hash source?

Pooled argument bits per literal byte, 9,059 bytes / 16 fitted-tokenizer-independent held-out training repos. Same six-layer byte trunk, 48 fit repos, batches, 32 updates, and initialization seed within each comparison. The ordinary missing-ID sentinel replaces removed inputs, leaving all multipliers, head allocations and 653,440 table + 5,120 projection parameters alone. Full and neither are archived controls (not retrained here).

| Retained hash history | Seed 46111 | Seed 46112 |
|---|---:|---:|
| Neither | 3.475634 | 3.352897 |
| Nearest byte only | 3.179812 | 3.106068 |
| Two-back byte only | 3.298374 | 3.186172 |
| Both (current production geometry) | 3.190413 | 3.075764 |

Either historical ID beats neither on all 16 repos for both seeds. But only the trigrams see the two-back ID, whereas **all four** heads see the nearest ID. The direct contrast confounds distance with the number of history-sensitive tables. See `../hydra-lagdistance` for an equal-head control. Full vs nearest-only splits signs: no evidence to delete the two-back input in production.

`coverage.py` independently reconstructs all 32 training batches and EOS/window-safe keys. Exposure is counted per held-out predictor and head: `held_exact` saw the exact key in the batches, `held_row_only` reached an occupied row through a never-seen key, and `held_empty` reached an untouched row. These partition the 9,059 argument predictors per head. On the full trigram heads 6,975/7,007 exact keys were encountered (occurrence weighted by held-out targets, not distinct keys); current-only heads saw 9,027/9,031, yet produced worse BPB. Coverage alone is not a model quality score. The actual training lookup hook's distinct row counts match the independent counts for all 16 near/far seed-head cells.

Setup: same Stage-5 research workspace as `../hydra-lagcontrol`. `python3 -IB run.py NEW_JSON`, `python3 -IB coverage.py NEW_COVERAGE_JSON`. Verify without dataset: `python3 -IB check.py ../hydra-lagcontrol/paired.json ../inkling-stage5-screen/screen.py result.json`. Checks include synthetic packed/EOS scalar lookup parity, endpoint forward parity, denominators and repo wins. Only source and aggregates published; no checkpoints. Byte-only results, not official subword BPB or a time comparison.
