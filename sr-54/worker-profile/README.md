# Where do the four fused preprocessing workers spend time?

Claim `2b46a45`. Diagnostic of the unchanged staged `sr-54/source-decode@e02908f` pass 1. A fresh V4096 tokenizer is fitted on train; both arms use it on the same 256 regularly spaced whole training sessions. Four alternating pairs with fresh four-worker fork pools. Each worker times its entire function and, in the instrumented arm only, five non-overlapping calls. `other` is worker total minus those calls (includes ID conversion, shard writes, Python overhead, instrumentation outside scopes). The pool wall timer includes process launch, dispatch, pass 1, transport of returned metadata and teardown. Fit, merge, metadata scan, digest checks, GPU training and scoring are not timed. No profiling code in submission archive.

Report per-process CPU (summed across four workers, including any process threads) separately from wall time on the single longest-running worker in each block. Pooled fractions weight slower blocks more than faster ones. CPU fractions are not fractions of total official wall time. Each run checks all token and category shard bytes, lengths, prompt/session hashes and repository fields against the first uninstrumented run. Reproduce with `OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I profile_workers.py`.

## Results and decision

All 14,846,423 token/category pairs and all metadata matched across eight arms. Pooled shares of worker time:

| Scope | Sum of worker CPU | Longest worker wall |
|---|---:|---:|
| Packed source decode | 5.44% | 4.84% |
| Extract repository | 0.45% | 0.54% |
| Fitted BPE encode | 38.31% | 39.18% |
| Training category tagging | 43.81% | 45.84% |
| Document hashes | 0.30% | 0.11% |
| Remaining pass-1 work | 11.68% | 9.48% |

The uninstrumented pool took 16.721 s median; instrumented 18.336 s, slower in all four pairs. Read the percentages as approximate attribution, not as uninstrumented timings. Fitted encoding plus tagging, not decoding, accounts for about 85% of the slowest worker's observed wall. Prioritize testing equivalent, batched **fitted BPE encoding** in a full worker-phase benchmark; retain the exact serial encoder as the oracle. Avoid more isolated source-decoder tuning until production profiling indicates otherwise. No effect on official dispatch order, GPU steps or likelihood measured.
