# Batched prompt shards inside the static selection plan

Claim `cadefe3`; candidate `sr-54/static-prompt-shards@ac0521a1`, original function `sr-53/macro-static-agreement@b16c18d1`. Only the shard-assignment function varies. This follow-up tests whether the singleton-heavy case occurs on real train hashes and whether its component saving survives other planning work.

Fresh reduced V4096 fit (one system-body symbol, seed-0 pre-fit exclusion), unchanged four-worker decode/fit-codec-encode/tag/hash pass on **512 evenly spaced whole train sessions**. 28,088,086 fitted-token/category positions. Of 510 distinct prompt hashes, 508 were singletons and two occurred twice. This measures a subset, not the full-corpus duplicate frequency. Both timing arms used the same frozen outputs and intrinsic repository fallback, avoiding unrelated fit or scanner-readiness differences.

For eight seeds, the original and candidate matched int32 shard assignments, counts, held/excluded IDs, inclusion probabilities, repository IDs and selection statistics. At seeds 0 and 7, compared epoch masks, every ordered bin/segment, bounds, costs and rank permutation for T16384/epoch 0 and T32768/epoch 1 using the fitted lengths and real session hashes. Both had nonempty holdouts. No corpus products or hashes are published.

| Operation | Median elapsed ms, original → batched | Median process CPU ms | Lower pairs (wall / CPU) |
|---|---:|---:|---:|
| Shard assignment only | 17.759 → 1.984 | 0.820 → 0.136 | 8/8, 8/8 |
| Fixed-fallback planning (assignment + split + inclusion weights) | 61.863 → 53.548 | 3.212 → 2.337 | 6/8, 8/8 |

Eight alternating-order pairs. Within an arm, time per call is averaged over 16 assignments or 4 planning calls. These are separate measurements, **not additive**. Host scheduling affected elapsed time. Planning here excludes async metadata polling, distributed broadcast, resampler construction, downstream pack, training and scoring. On this real subset, the broader saving is less than one millisecond of process CPU in a one-time operation. No production-size result, dev BPB or change to the staged static control.

Reproduce: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python3 -IB /path/to/check.py`. Raw paired timings and aggregate counts in `attempt.json`.
