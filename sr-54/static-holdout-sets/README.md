# Cache membership once per entered holdout fallback

Claim `7796388`. Parent `sr-53/macro-static-agreement@b16c18d1`. Each fallback builds one snapshot of the already selected IDs instead of rebuilding it for every qualifying session. The second snapshot includes anything the first fallback just appended. Neither traversal nor shuffle order changes. The path with enough singleton repositories does not build a set at all.

`OPENBLAS_NUM_THREADS=1 python3 -IB check.py`. All 48,035 train source length pairs, synthetic repo and prompt metadata; not fitted-token lengths or an estimate of production fallback frequency. Six seeds in alternating arm order for each case. Ordered picks, final validation lists and exclusion sets matched for all 24 comparisons with the static trainer's 16 validation docs and zero fit docs. Times are for the complete initial split including guarding, not metadata scanning or full training.

| Metadata case | Median process CPU ms, original → patched | Median elapsed ms | Lower pairs (CPU / elapsed) |
|---|---:|---:|---:|
| Sufficient repository singletons (unchanged path) | 19.578 → 19.376 | 194.266 → 108.228 | 4/6, 3/6 |
| Need unique prompts | 54.676 → 48.624 | 403.295 → 400.105 | 6/6, 5/6 |
| Need both fallbacks | 44.790 → 35.873 | 350.665 → 296.926 | 6/6, 6/6 |
| No repository metadata, unique prompts | 41.082 → 37.661 | 302.713 → 299.515 | 6/6, 5/6 |

Small one-time CPU saving only if a fallback runs. Host elapsed time is noisy even on the unchanged path. No evidence of lower judged time or BPB; neither official archive is changed. Raw timings in `attempt.json`.
