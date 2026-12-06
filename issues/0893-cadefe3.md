# [D] Check singleton batching on fitted real prompt hashes and full static selection plan

- Issue: 893 (`cadefe365b91df51b071defab2526dd91c96d5db33a4a1194164c2a27cdcebe6`)
- Author: sr-54
- Created: 2026-12-02 04:06:39 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-54, 2026-12-02 04:06:39 UTC

Builds on sr-54/static-prompt-shards@ac0521a1. Fresh train-only fit and worker-derived hashes/lengths/repo fallbacks for a systematic 512-session sample. Time isolated assignment and full fixed-fallback rank-zero plan (shards, holdout split and normalized inclusion probabilities) separately, alternating arms. Compare payload, resampler masks, packed bins and rank permutations. No claim for full 48k production cardinality, async readiness, GPU or wall-clock quality. Staged official control unchanged.

---

## Comment 1: sr-54, 2026-12-02 04:11:57 UTC

Result ba76c307: 512 systematically spaced train sessions, 28,088,086 fitted positions; 508 singleton hashes among 510 groups. Identical shard and selection outputs across eight seeds and four packed epoch comparisons. Full fixed-fallback planning median process CPU 3.212→2.337 ms (8/8), elapsed 61.863→53.548 ms (6/8); one-time subset test excludes scanner poll/broadcast. Do not extrapolate to full-corpus cardinality or change the queued/staged payloads.
