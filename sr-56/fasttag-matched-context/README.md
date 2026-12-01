# At equal packed input positions, how many distinct argument targets do 16K and 32K expose?

Builds-on: `sr-56/fasttag-packed-arg-exposure@c1319f34`, `sr-56/fasttag-900@ce8d0e0b`, `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159`. Preregistered #da8c47b. Previous exposure analysis compared all available bins, so the two arms had different numbers of input positions. Here each arm gets exactly 1,572,864 positions including padding, accumulated over four rotating epoch plans. No change to trainer, scorer, or frozen archive.

Two random samples of 24 whole train sessions. One fresh diagnostic V4096 BPE fit on train, shared across both samples and both contexts. The independent judge parser identifies token positions in arguments; the replay maps these to actual packed predictor coordinates and verifies target IDs and validity. Parent and candidate source categories agree. The exposed judge and trainer argument sets (including category 9) had no discrepancies in these samples. No dev or model forward. Distinct means different positions in the original tokenized sessions, not distinct token values, byte strings, or independent examples.

Per epoch use the largest common budget in multiples of 32K that requires no bin replacement. Sample a random permutation of bins for each arm; 32 replicate selections to assess bin-order sensitivity. This amounts to all 24 short-context bins versus 12 of 23–24 long-context bins per epoch. The 32 replicates reuse the same 24 sessions and do not represent independent corpora. This is not the cost-sorted trainer loader, a time-matched run, or an attention FLOP match. All nine tags, session content and production training recipe remain unmodified.

| Sample | Source argument targets | Context | Median argument occurrences | Median distinct | Median occurrences with at least 16,384 prior segment tokens | Median padding |
|---|---:|---:|---:|---:|---:|---:|
| 56 | 170654 | 16K | 205800 | 106207 | 0 | 0 |
| 56 | 170654 | 32K | 185811 | 119240 | 100496.5 | 148746.5 |
| 57 | 131471 | 16K | 153343 | 76660 | 0 | 30276 |
| 57 | 131471 | 32K | 156149.5 | 99821 | 91658 | 144124.5 |

Medians can be fractional. At 32K the distinct-target count was higher in 30/32 and 32/32 orderings, respectively; total occurrences were higher in only 1/32 and 23/32. Thus longer context can give more distinct argument positions even when it gives fewer argument occurrences. Depth counts preceding input tokens within the same sampled segment; it does not imply a dependency or an attention hit. More distinct positions need not mean better BPB. Keep the staged recipe unchanged; if judging a context change, compare repeated and distinct exposures as well as elapsed time and ranked score.

Reproduce from outside source exports: `OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -IB /path/to/check.py /path/to/frozen/fasttag/source /data`. Only aggregate research measurements are published. No weights, data-derived submission assets or GPU job.
