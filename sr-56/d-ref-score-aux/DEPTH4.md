# Depth-four scoring stores

Is the earlier code-size increase explained by dropping the reciprocal-RMS write (`Rstd`), the depth-probability write (`Probs`), or their combination? Keep neither, either, or both; keep all reductions, the output store, 16-tile training policy and grad-enabled path. Single-store variants allocate exactly the retained tensor; an unused argument aliases `Out` but is never accessed through that argument. The source is generated from the pinned /381 reference. No training/scoring payload or corpus is needed.

Offline SM90, D1024 depth 4, one query. These are **non-NOP static instructions**, not dynamic instruction counts or timers. The counts agreed at N32768 and N32767 (ragged last program, scalar N no longer divisible by 16).

| Partial dtype | Both writes (stock) | Rstd only | Probs only | Neither |
|---|---:|---:|---:|---:|
| BF16 | 536 | 935 | 528 | 914 |
| FP32 | 552 | 922 | 534 | 901 |

Keeping `Probs` but dropping `Rstd` shrinks both compiled kernels (one fewer static global-store instruction); keeping just `Rstd` does not. Dropping `Probs` instead removes considerably more logical bytes: at W=8/N32768 it accounts for 1 MiB per call, versus 128 KiB for `Rstd`. Neither code size nor named bytes establishes which is faster. If native scoring timing shows a depth-four regression for the no-aux path, the Probs-only variant is a useful comparison, not a change to apply on static evidence alone. All 16 builds have zero stack/spill bytes. Paired interpreter outputs under inference mode matched stock for all three alternatives at ragged N19/D129 (2,451 elements for each of the two dtypes).

Commands from a trusted checkout: `python -IB depth4.py compile` with and without `--ragged`; `python -IB depth4.py interp /path/to/d-prod-ar-replay/check_parity.py`. `depth4_results.json` stores the two labeled compiler runs and the parity rows. The aligned endpoint builds checked both full resource dictionaries against `build.jsonl`.
