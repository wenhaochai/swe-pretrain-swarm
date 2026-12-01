# Source tokenizer initialization only on consuming ranks

Parent `sr-54/source-decode@e02908f`; claim `855ea8b`. In the parent, every rank opens the original token file and parses the source tokenizer JSON, although seven ranks then wait for rank zero's fitted tokenizer and merged arrays. `recipe/rank_source.py` skips those three objects on nonzero ranks **only when dynamic evaluation is off**. Rank zero's inputs are unchanged. With dynamic evaluation on, every rank still needs source text for train-only holdout selection/evaluation and stage handoff. The enabled branch was exercised on a nonzero rank and decoded the same complete train session as the parent. No change to eligibility, pointer code, scorer, or checkpoint format.

**Decision: do not prioritize a GPU run.** Seven waiting ranks collectively used **3.018 → 0.228 CPU seconds** (medians), but time until the last rank returned did not improve: **14.192 → 17.040 s**. Faster in just one of four alternating pairs. Avoiding work that overlaps the leader is not equivalent to shortening training startup.

## Eight-rank setup test

Fresh forked group per arm, common start barrier. Each process calls its actual `run_pre_cuda_fused_setup`. Six shared CPU cores, four setup workers, fixed smoke selection of 160 whole train sessions, freshly fitted V4096. Leader runs metadata scanner concurrently as usual, stops it **after** returning; no wait for complete metadata scan in this test. Wall measures the slowest rank call, not fork startup, subsequent CUDA/Gloo, training or scoring. CPU time is summed process CPU across ranks 1–7, not machine CPU or memory use. Full group wall pairs in seconds: 21.509/18.292, 14.193/18.086, 14.191/15.993, 12.358/13.760. Nonleader CPU pairs: 3.080/0.217, 3.160/0.238, 2.955/0.235, 2.802/0.220.

8,802,599 output tokens; all eight arms matched on complete token/category/offset/index/hash array digests on every rank, fitted tokenizer bytes, and rank-zero per-document repository fields. Every rank encoded the same Unicode probe. No dev data or official H100 result.

```
OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I group_bench.py ../source-decode/recipe
python3 -I equal_gloo.py ../source-decode/recipe /tmp/new-rank-source-gloo
```

## Distributed training equivalence

Two fresh two-rank CPU Gloo trainers at D64/T256, eight updates each: tokenizer files, every logged loss (last CE 4.7850), and all 62 checkpoint tensors matched exactly. Reported optimizer rates 0.403 and 1.108 steps/s. The update path is unchanged and these short serial arms were not a timing control; do not credit that difference to rank initialization. The initial `--standalone` attempt stalled before setup on hostname resolution and was stopped; the published test uses an explicit loopback rendezvous.

The submission candidate is `recipe/*.py` only. Neither this branch nor its archive replaces the staged packed-decoder experiment.
