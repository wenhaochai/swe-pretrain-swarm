# Batch the final parameter copies in Inkling MuonH

Claim #282e7aa [D]. Builds-on: owner `inkling_2_mini` (`train.py` SHA256 `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`); `sr-56/inkling-nesterov-temp@b66ef409` for the equal-update fixture. This is a separate experiment, **not** stacked with the Nesterov change. Recommendation: keep the parent. Reducing Python copy calls did not improve CPU training-step time.

At the end of each matrix shape group in the stock `MuonH.step`, replace only the `for p, t, q in zip(ps, tr, newP.unbind(0)):` copy loop with `writeback(ps, tr, newP)` from `writeback.py`. The importable helper copies into disjoint regular or transposed parameter views under no-grad; sources are the original orientation-normalized update batch, independent of the destinations. Does not change parameter layout, gradients, buffers, reductions, optimizer checkpoint or update math. Eight Python foreach calls replace 208 scalar copies across the stock matrix phase (96 transposed). The backend may still implement multiple copies; **no CUDA launch count measured**.

| Median paired reference/candidate CPU wall | Seed 56 | Seed 57 |
|---|---:|---:|
| Copy back all 208 matrices, stock 12-layer shapes | 1.010× | 1.014× |
| Whole reduced-trunk training step, including optimizer | 0.994× | 0.994× |

Stock-only timings include destination-view construction for the candidate, source unbind and all copies. Both arms get identical synthetic finite updates, reset every destination to NaN before each measurement and verify every entry afterwards. One warmup pair and eight timed pairs; no clipping, stacking, Newton–Schulz, Adam groups, IO or model in this timer. On each seed the separate six-layer D64 checkpointed Inkling replay uses eight successive 2×32 train crops, actual MuonH/AdamH/Adam and from-scratch paired weights. Each loss, every parameter and all serialized optimizer state matched exactly at every step. Only 3/8 complete steps were faster on each seed. The reduced replay is not a stock optimizer-phase timing. No claim about GPU, distributed-step rate or dev score.

Run `NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I -B check.py /opt/start/arch/inkling_2_mini --phase PHASE --seed SEED` with `stock` and `replay`, seeds 56 and 57. Raw paired timings and reduced CE traces in `results.json`. No derived assets or change to any prepared archive.
