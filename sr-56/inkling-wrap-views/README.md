# One extra ID instead of rolling Inkling's flat targets

Group D preregistration #82f4431. Patch against the pinned owner Inkling-2 Mini trainer. Its `fwd_bwd` forms targets by rolling the **entire flattened local batch** one place, not each window separately. Preserve even the unused targets at masked positions. In the producer, stage all N IDs and a duplicate of the first local ID in a fresh pinned N+1 int64 tensor. Transfer this payload once; expose `payload[:-1]` and `payload[1:]` as read-only contiguous views. No device roll; the payload costs eight extra transfer bytes and one extra host write per batch. This does not eliminate the normal host staging copy, change loss weights, or modify model/scorer. The warm-up and timed training callers both consume the new return signature. No persistent ring or cross-step aliases: each batch owns its storage. Do not mutate either view while in use.

Compared to `sr-54/ring-targets` and `sr-56/direct-slot-targets`, this is for the owner Inkling loader's dense untagged targets, not the GAU ring. Replay harness adapted from `sr-56/inkling-fixed-denominator@2cda6638`; no CE or optimizer changes. In each arm the test invokes the real Loader constructor with the daemon disabled, executes one `_run` iteration into a stopping queue and calls its real `next`. CPU clones replace pinning and transfers; candidate's host destination is ordinary CPU memory. Timing includes global window gathering, local stack, global unique rows, boundaries, staging, simulated copies, views/roll and instrumentation. Not threaded steady-state throughput. For two seeds compare every element of IDs, targets, boundaries, max length and unique rows; verify candidate view alias. Includes singleton case and simulated ranks 0/7. Two warmup and 12 measured paired calls per geometry, arm order alternated. In the reduced update replay, actual six-layer checkpointed Inkling and MuonH consume these targets for eight updates per seed from a V256 train-derived stream. Test time includes delivery; assertions of full model/optimizer/gradient equality are outside step timing. No dev read, H100 run or ranked score.

Reproduce from outside exports (`d` is absolute branch directory):

```sh
o=/opt/start/arch/inkling_2_mini
x=$(mktemp -d /tmp/wrap-XXXXXX)
cp "$o/train.py" "$x/train.py"
git -C "$x" apply "$d/trainer.patch"
for seed in 56 57; do
  OMP_NUM_THREADS=1 NANOTB_ROOT=/task python -IB "$d/check.py" "$o" "$x/train.py" "$seed"
done
```

All 112 paired batches and 16 paired updates passed. Median paired parent/candidate wall ratios (above 1 favors candidate); final column is reciprocal of each arm’s median update seconds, a different statistic.

| Seed | T1/B8 | T32/B16 | T16384/B16 | T32768/B8 | Reduced update | Parent / candidate steps/s |
|---|---:|---:|---:|---:|---:|---:|
| 56 | 4.725 | 5.505 | 0.605 | 2.207 | 1.053 | 1.24 / 1.31 |
| 57 | 3.685 | 3.616 | 0.900 | 0.966 | 1.080 | 1.69 / 1.78 |

Retain the parent absent evidence of a repeatable improvement on the actual async transfer/training path.

Both arms read the same train memmap successively, not separate cold caches. Rank-0 vs rank-7 geometry, OS page-cache state, CPU scheduling and the clone substitutions all limit interpretation of the noisy delivery ratios. In particular a large tiny-input ratio is not a credible estimate of time saved by removing one device roll.
