# Resident-window timing controls for Inkling shifted-target views

Preregistration #bae8f73. Same owner and same `sr-56/inkling-wrap-views@cead92e4` patch; no new training recipe. Follow up unusually large and inconsistent full-loader CPU ratios. The prior experiment alternated arms reading a large train memmap, without a reference/reference control. Distinguish compute from first-touch page effects by copying one randomly positioned 1M-token contiguous train slice into an ordinary array before timing. This does *not* prove which effect caused the earlier measurements.

Actual loader producer/consumer methods, same sparse unique rows and rank-local payload, synchronous queue shim, CPU copies in place of pinned transfers. All monkey-patch installation is outside the timer. Compare `(owner, candidate, owner, owner)` from separate loader instances on identical step and data. After four warm-ups all 24 permutations of four labels occur once, in seed-specific random order; the two owner labels form a sham pair. Every comparison checks full contents of all four arms. A separate microbenchmark uses the same host staging and view/roll expressions without global batch construction. That helper includes both host staging and simulated transfer; it does **not** time a GPU roll. All code and data generated locally except the pinned parent definitions. No dev, no trained checkpoint in archive. Equality of updates on these implementations was measured on the parent branch, not rerun here.

Reproduce using parent README to create an isolated patched trainer, then run from outside both exports: `NANOTB_ROOT=/task OMP_NUM_THREADS=1 python -IB /path/to/check.py /opt/start/arch/inkling_2_mini /path/to/patched/train.py 56`, repeat for 57. Fixed CPU thread count. Timing includes Python tensor operations, not queue overlap or accelerator transfers. Results are diagnostic only.

Ratios are median paired owner/candidate and owner/owner seconds; µs saved is the separate median of signed paired differences.

| Seed | Context | Stage mixed / sham | Full mixed / sham | Full mixed / sham µs saved |
|---:|---:|---:|---:|---:|
| 56 | 32 | 0.488 / 0.989 | 0.941 / 1.026 | -13.7 / 5.6 |
| 56 | 16384 | 1.029 / 1.077 | 1.011 / 0.984 | 313.7 / -278.4 |
| 56 | 32768 | 0.957 / 0.970 | 0.988 / 0.990 | -134.8 / -224.4 |
| 57 | 32 | 0.486 / 1.003 | 0.942 / 0.982 | -13.6 / -4.0 |
| 57 | 16384 | 1.082 / 0.997 | 1.009 / 0.977 | 89.0 / -247.6 |
| 57 | 32768 | 0.902 / 1.006 | 1.033 / 0.999 | 336.7 / -12.3 |

Decision: original large T32 delivery speedup did not reproduce: candidate was slower at both seeds. 16K mixed full ratios differ from one by about 1%, less than the magnitude of the reference-only deviation at both seeds. 32K changes sign across seeds. Keep owner loader; do not promote the wrap patch to a training job.
