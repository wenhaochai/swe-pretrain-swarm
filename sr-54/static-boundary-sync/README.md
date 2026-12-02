# Skip a discarded scalar read in static scoring and train-holdout EMA evaluation

Claim `7798971`, builds on `sr-54/static-scan-replay@e0dcf480`. The original Torch document-boundary helper returns `(cu, max_len, positions, keep)`. Both static logits and the train-holdout evaluator discard `max_len` and pass the actual input length to `hidden`. Both now request only `(cu, positions, keep)`. The old four-output API still computes the exact longest length for callers that request it, including zero for empty inputs. No persistent state, model shape, forward length or attention window changes. The training loader's NumPy calculation is unchanged.

Using TorchDispatchMode on a nonempty 32K boundary call, observed **one → zero** `aten._local_scalar_dense` ops. This does *not* make the GPU path synchronization-free: `nonzero`, for example, is unchanged. No GPU profiler or GPU benchmark here.

The original four outputs, compatibility API and tensor-only outputs match on empty, singleton, strided, dense/sparse/absent EOS inputs. Independently loaded the same local train-only D64/V1024 checkpoint into both wrappers. All `[3,289,1024]` logits matched in raw bytes on multi-document input; per-token bits also matched on three 289-token train crops under the judge's overlapping 128-token windows. Both causal/stateless probe maxima zero. A separate call to the actual holdout evaluator with repeated train tokens and **synthetic** target categories matched exactly, including 843 selected bytes. This tests its integration, not a new EMA choice or dev score.

Eight alternating-order, warmed CPU pairs. Median ms per call (original → candidate):

| Operation | Wall | Process CPU | Paired wins wall / CPU |
|---|---:|---:|---:|
| Boundary calculation (1 × 32768, 32 calls/arm/pair) | 13.792 → 13.065 | 0.641 → 0.559 | 3/8, 6/8 |
| Full static logits (1 × 289, 6 calls/arm/pair) | 209.609 → 179.700 | 8.055 → 8.083 | 6/8, 5/8 |

A lower median wall is not a consistent boundary timing win; full-forward process CPU was effectively unchanged. This is a native GPU profiling candidate, not a demonstrated scoring or training speedup. The same-checkpoint test is not a fixed-update comparison. `attempt.json` has the raw paired measurements. Repeat with `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB /path/to/check.py REPLAY_RUN` on a local output from `../static-scan-replay/replay.py`. No fitted products are distributed; not in official job 3.
