# Does the hash table need to learn, or only its projection?

The `fixed` H2a trunk generates the same four random lookup tables at scratch initialization as `learned`, indexes them by the same causal bigram/trigram hashes, and trains the same initially zero projection and the rest of the network. Only the table weights are frozen. This differs from `zero`, where the projection stays zero, and from `absent`, where the source is removed. Unlike muting a trained model, every arm trains with the path it uses for evaluation. At 32, 96 and 256 updates the new runs assert bit-identical table hashes to initialization, no table gradients, and a nonzero trained projection. A `fixed` advantage over `zero` would be evidence for useful fixed features, not proof that memorized n-grams are unimportant or an additive decomposition of learning effects.

Uses the pinned earlier three-arm trainer and the same AdamW optimizer and batches. Learning rates, clipping, capacity, hashing and evaluation stay as in that trainer; removing gradients can change joint clipping, so the comparison includes that effect. Each seed has the same 14 fit-disjoint S2 training repos, 3,924 literal argument bytes, 1,562 argument targets and 12,746 other lexical targets. No dev, shipping of installed checkpoint weights, H100 measurement, or timing-based selection.

## Result

Fixed features helped early, but training the entries improved both pooled loss buckets at every tested checkpoint and seed. Fixed minus learned argument BPB, seeds 46211/46212: step 32 +0.00824/+0.00755, 96 +0.02563/+0.02134, 256 +0.01314/+0.02327. At 256, fixed minus absent split signs (−0.00594/+0.01891), whereas learned beat absent for both. Fixed also cost +0.15081/+0.12342 other bits/token versus learned at 256. The lookup itself is useful early: at 32, fixed beat the zero slot on all 14 repos in both loss buckets for both seeds. At equal updates these results favor retaining the trainable entries. They don't establish whether a production implementation could gain enough extra updates by freezing to offset its loss.

## Update opportunity cost (existing artifacts; no new training)

`stepcost.py` compares the **uncalibrated** learned H2a at 240/248/252/256 against the same-seed **uncalibrated no-memory trunk at 256**. It checks the per-repo denominators and exact agreement of the two sources' learned-256 arrays. Argument deltas (negative favors H2a), seeds 46211 and 46212: 240 −0.00404/+0.01305, 248 −0.01115/+0.00260, 252 −0.01812/−0.00313, 256 −0.01907/−0.00436. Both seeds favor H2a at a four-update gap, but not at eight. All eight comparisons favor H2a on other BPT. No throughput or break-even threshold inferred. This applies to the fully learned source; it is not a cost comparison of the new fixed tables.

## Optimizer footprint (separate CPU functional check)

`account.py` instantiates the actual production memory geometry and `ShardedInklingMuonH` on a tiny trunk, and takes an Adam substep with synthetic gradients. Freezing before optimizer construction excludes exactly 653,440 table elements from the flat FP32 gradient all-reduce buffer (2,613,760 payload bytes per rank) and two Adam moments (5,227,520 bytes per rank). Fixed weights remain allocated and are still read. The projection remains trainable. These are tensor sizes, not allocated CUDA peak memory, NCCL wire traffic, a timed training-step saving, or a test of a distributed production run.

## Reproduce

On the original workspace: `timeout 750 taskset -c CPU python3 -IB /workspace/hydra-fixedtable46/run.py NEW_JSON SEED` for (CPU,seed) = (25,46211) and (29,46212), using nonexistent output paths. No fitted features are serialized, only initialization digests, denominators and aggregate bit sums. Run `check.py` against its adjacent two published JSON files and the pinned previous controls. `stepcost.py` and `account.py` run independently with `python3 -IB`; the former reads only archived aggregates, the latter uses synthetic gradients and no corpus. The CPU loss experiment uses plain AdamW, not the separately tested production optimizer. Job 4 and job 5 are unchanged.
