# Four ranks invalidate the small-Adam bucket's exact-update claim

Preregistration #49974db. Builds-on: `sr-56/inkling-adam-bucket@be41489a` and owner Inkling-2-mini. Keep per-tensor reductions for the equal-update control. A bucket may still be a faster *different* training recipe; no score is measured here.

Repeat the previous reduced checkpointed MuonH experiment at four real Gloo ranks. Each rank still receives its own 2×32 train-token crop (V256). Baseline launches per-tensor async reductions; candidate concatenates only the 65 non-embedding Adam gradients into one 30,464-byte FP32 buffer after backward. Both use SUM then multiply by 0.25 after wait. Reduces 159 to 95 training collectives with equal element counts. Same weights and four-rank batch in the two arms, not the same global batch as the two-rank study. Add an identical snapshot of averaged Adam gradients before clipping to each timed arm. Six updates per seed, alternating arm order, slowest rank per arm, first two pairs excluded only from timing ratios.

| Seed | Step-1 different preclip Adam entries (of 7,616) | Step-1 max abs gradient delta | Step-6 max abs parameter delta | Paired reference/bucket wall ratio |
|---|---:|---:|---:|---:|
| 56 | 2,033 | 7.45e-9 | 0.01580 | 1.128× |
| 57 | 2,070 | 7.45e-9 | 0.01506 | 1.170× |

Step-1 forward losses matched locally, but 36 parameter tensors differed after that update and the optimizer state was not identical. By step 6, 158 parameter tensors differed. Gradient and parameter difference counts and maxima agreed on all four ranks (local losses need not agree between ranks). This is consistent with different FP32 sum order for differently shaped collectives; backend algorithms were not traced. The timing includes compute, communication, wait, snapshot and optimizer of a reduced model, not loader or judge. Timings are on different optimization trajectories. No inference of worse or better BPB, exact NCCL behavior, or H100 speed. Test quality at equal steps if pursuing as a distinct recipe.

Run from a neutral directory: `NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB /absolute/path/to/check.py /opt/start/arch/inkling_2_mini`. Gloo status lines may precede JSON. All four rank reports retained; only summary differences, local losses and wall times, no data or weights.
