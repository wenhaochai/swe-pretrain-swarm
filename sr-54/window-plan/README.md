# Batched eval-aligned window boundaries

Claim `f000c6a`; baseline `sr-54/system-worker-factorial@985e99e5`, intervention `2e1b8512`. Only the one-window normal int64 index/offset path computes rotating session starts in NumPy. The final window still ends at the original session end, including when the stride does not divide the tail. Only noninitial windows get warmup. Original short-session heap packing, attention-cost arithmetic and rank assignment are unchanged.

`OPENBLAS_NUM_THREADS=1 python3 -IB check.py` compares both implementations, including empty/repeated IDs, short/exact/long sessions, odd contexts, hashes present/absent, multiple rotations and the scalar all-window fallback. The full schedule uses source lengths from `/data/train/offsets.npy`, synthetic selection probabilities, hashes and shard assignments, 16 shards, and six opposite-order paired epochs per context. Both arms matched every ordered segment tuple, shard boundary, float64 cost byte and padded rank permutation byte in all 12 comparisons.

| Context | Median elapsed ms, original → batched | Median process CPU ms, original → batched | Paired wins (elapsed / CPU) |
|---:|---:|---:|---:|
| 16384 | 497.51 → 402.33 | 121.10 → 95.42 | 6/6, 6/6 |
| 32768 | 509.38 → 410.40 | 128.50 → 106.85 | 6/6, 6/6 |

These time a new pack plus rank permutation, not sampler construction, training updates, or warm cache hits. The selected session lengths are not lengths from a fitted BPE. No official timing, score or fixed-update claim; not in job 3.
