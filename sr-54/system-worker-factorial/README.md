# Which change reduces system-body preprocessing time?

Claim `dc77984`. The joint comparison (`sr-54/system-packed-role@421e3191`) could not distinguish the effect of the decoder from the role tagger. Cross the original `sr-53/system-body-token@d0609844` source decoder with `sr-54/source-decode@e02908f` packed gather, and the original tagger with `sr-56/span-role-tagger@7614aa51`. One shared, freshly fitted seed-0 V32768 tokenizer with the runtime pre-fit exclusion. All arms use the same 384 train documents. Measure four-worker pass through merge and pool teardown on six CPUs, not fit or table construction. Compare merged tokens/categories, lengths, prompt/session hashes and ordered fallback names outside timing.

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python3 -IB check.py`. Arm 0 = original, 1 = packed only, 2 = role only, 3 = both. Four blocks balance each arm's position and all within-block ordered predecessor pairs. Compare within-block ratios for 0/1 and 2/3 (decoder at each tagger), 0/2 and 1/3 (tagger at each decoder). Report elapsed wall separately from summed reaped worker CPU; four blocks on one host are not independent machines. No change to staged or official archive.

## Results

All 16 passes matched on 15,877,527 token/category positions and ordered metadata. Arm medians in seconds (original, packed, role, both): wall `35.280, 27.296, 24.021, 25.048`; summed child CPU `11.893, 10.160, 9.874, 8.245`.

| Change | Median within-block wall ratio (wins) | Median within-block child CPU ratio (wins) |
|---|---:|---:|
| Add packed to original | 1.408× (3/4) | 1.173× (4/4) |
| Add packed to role | 1.118× (3/4) | 1.183× (4/4) |
| Add role to original | 1.430× (4/4) | 1.203× (4/4) |
| Add role to packed | 1.093× (3/4) | 1.222× (4/4) |
| Add both to original | 1.539× (4/4) | 1.432× (4/4) |

Ratios divide the comparator time by the changed time within each block, then take the median. They are not ratios of the arm medians. Both changes independently reduce worker CPU in these trials. Both together beat the original on elapsed time in every block, but did not beat either individual change in every block. Keep the combined candidate staged; these timings neither establish the fastest judged recipe nor measure BPB.
