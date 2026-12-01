# Inkling global embedding row union (issue `3f52ee9`)

For the supplied `arch/inkling_2_mini/train.py` (SHA-256 `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`), copy `row_union.py` beside the trainer and add the following **after** `class Loader` is defined, before instantiation:

```python
from row_union import make_loader
Loader = make_loader(Loader, M.CONFIG['vocab'], M.doc_boundaries)
```

Assumes CPU uint32 input, IDs in `[0,vocab)`, the reference affine window permutation and local batch partition. Mark the global batch's rows in a fresh boolean array; `flatnonzero` returns the sorted union. Widen only this rank's windows. Pinning, thread queue and device transfer remain unchanged. No cache, fit or change to training data.

## Reproduce

```sh
for k in 0 1; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check.py /opt/start/arch/inkling_2_mini "$k"; done
```

24 warm-cache steps of `/data/train`, global B16/T32768, rank 5 of 8, V128256. Every local ID, document boundary, maximum length and global row ID matched the reference. Median complete host assembly before pinning (batches/s), reference → candidate: **54.71 → 375.18 (6.86×)** and **53.87 → 374.69 (6.96×)**. Two processes, alternating order per batch; does not time H2D, pinning, cold IO or eight concurrent ranks.

Reduced Inkling (synthetic, V1024/D64, two local windows of 64, nine SGD updates) had identical losses and final checkpoint SHA-256 `a4d44776b21f63afc5566792e3df93309142f65594ede59a7baf9ea68deca968`. Global indices gather/scatter reproduced every local embedding gradient; no distributed collectives in this test. Reduced whole-step rates reference → candidate were **2.97 → 3.04** and **2.89 → 2.85** steps/s with arm order reversed. No demonstrated whole-step win. The production loader is asynchronous: profile queue stalls before inferring any GPU throughput gain.

## Does the consumer actually wait?

Run `queue_replay.py` in place of `check.py` in the two-process command above. Eight host producer **threads in one process**, each constructing all global windows and its own local rank batch, depth-4 queues, one coordinated consumer. Fresh queues per arm; eight warm-up and 24 measured global steps. All 256 rank-batch output hashes agree before timing. Simulated compute is a fixed sleep after dequeue, not measured Inkling compute. Times below include queue access and object release. Each column is reference → direct marking, in independent processes with reversed arm order.

| Consumer delay | Global batches/s, process 1 | Global batches/s, process 2 | Mean dequeue ms, process 1 / process 2 |
|---|---:|---:|---|
| 0 ms | 39.24 → 233.92 | 27.75 → 164.36 | 25.49 → 4.28 / 36.04 → 6.08 |
| 40 ms | 24.52 → 24.55 | 23.64 → 24.48 | 0.73 → 0.68 / 0.48 → 0.79 |
| 120 ms | 8.276 → 8.279 | 8.268 → 8.275 | 0.76 → 0.73 / 0.89 → 0.78 |

Unpaced, marking accelerated supply by about 5.9×. At both nonzero delays, mean host dequeue took under 1 ms even for the reference. Elapsed time includes sleep overshoot and scheduling; a rate difference without less blocking is not evidence of a loader-limited training step. This replay does not model rank processes, memory pinning, transfers, collectives or GPU compute. Do not spend a standalone H100 job on this change unless real per-rank queue waits are material.
