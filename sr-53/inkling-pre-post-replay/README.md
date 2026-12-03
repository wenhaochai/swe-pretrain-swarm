# Peak-stage selective replay: checkpoint the pre-attention path or post-attention path?

Builds-on: `sr-53/inkling-stage-checkpoint@68f2859c5` (unchanged staged H100 archive) and the exact `nanotb/364` Inkling trainer. Related: `sr-69/exp10-inkling1p-ckptstage-blmv-60m@24c008931` estimates how many **whole** loop blocks to checkpoint; here we choose **which dense sublayers** to checkpoint, while always keeping the attention intermediates. The two policies compose. Motivation: Korthikanti et al. (2022), *Reducing Activation Recomputation in Large Transformer Models*. Issue `4ad73f7`.

`partial_replay.py` supplies a drop-in `M.split_checkpoint_block = kernel(M, 'pre')` for the parent, with `post`, `both` or `none` controls. Install it only for a benchmark or separately HBM-certified stage; do not promote it based on the CPU data. `measure_partial.py` instruments distinct, non-parameter storage held via saved-tensor hooks from trunk forward to backward, and counts matrix-multiply work dispatched inside checkpoint recomputation. Operations outside recomputation, scalar ops, bandwidth, allocator peaks and compiler choices are not measured. Eager CPU attention allocates a dense score matrix; the CUDA paths differ. **Not H100 timings or evidence that any shape clears 62 GiB.**

At D=256, N=128, 12 physical layers with 6 eligible core layers, seed 55, the results were:

| Replay placement | Forward-saved storage (MiB) | Replay GEMM MFLOP |
|---|---:|---:|
| None |119.2|0|
| Both, all 6 core layers |69.3|1313|
| Pre only, all 6 |107.0|206|
| Post only, all 6 |81.8|1107|
| Both, first 2 |103.3|437|
| Pre only, first 3 |113.3|104|
| Post only, first 3 |100.9|554|

**Pre-only preserves 24% of the storage savings for 16% of recompute GEMM work.** On the D=128, N=192 fixture the corresponding ratios were 26% and 16%. This suggests pre-only as the first cheap HBM probe, but it is not necessarily enough: in run 364, reducing uncheckpointed allocation from 69.29 GiB to 62.0 GiB required 25% of the full observed 29.02 GiB difference. Prefer an explicit GPU probe rather than scaling CPU bytes. When pre-only fails, compare `pre+one` (pre in all six, post in the first only) against the two complete blocks. `pre+one` remains a *test mode* in the harness, not an automatic fallback in the submitted trainer.

For every tested route the harness compares full logits, CE, all parameter gradients and updated weights, and dropout RNG state against stock split checkpointing at each update. Use `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -IB /path/to/measure_partial.py /path/to/parent/job --dim 256 --nt 128 --steps 1 --seeds 55`. Use `--modes pre+one both:2` to restrict the comparison. Train-only, with compact-vocabulary IDs. No data-derived payload and no GPU submission for this CPU-only research branch.

**Mixed placement beats the first-two-block policy on both CPU surrogates**, but launches twice as many replay GEMMs. D=256, N=512, two identical updates: first two complete core blocks retained 449.55 MiB and replayed 1.749 GFLOP in 20 GEMMs; pre in all six core blocks plus post in the first retained 438.62 MiB and replayed 1.563 GFLOP in 40 GEMMs. Mixed saved 10.94 MiB and 10.66% of the replay GEMM FLOPs. Entire no-replay baseline: 503.64 MiB; full split checkpoint: 333.18 MiB. The two-update logits, CE, parameter gradients, post-update weights and RNG were bit-identical to stock. `mixed512.jsonl` has raw bytes and FLOPs. Native measurement is needed: twice as many smaller launches could overwhelm the FLOP advantage, and compiled graph lifetimes differ. Recommend comparing the two policies on the same native peak-stage batches rather than an extra standalone one-hour run.

**A launch-count control with similar retained storage.** On the same D256/N512 fixture and seed 56, replaying only post in the first three core blocks retained 442.74 MiB, just 4.12 MiB above `pre+one` (438.62 MiB). It issued 15 rather than 40 replay GEMMs, at the cost of 2.215 vs 1.563 GFLOP (+41.7%). The first two post-only blocks retained 462.87 MiB in 10 GEMMs (1.476 GFLOP). Both post-only policies matched stock logits, loss, gradients, weights and RNG on both updates (`post_depth512.jsonl`). If mixed replay disappoints on native step time, compare post-three on the same already-certified batch: this separates a lower dispatch count from lower replay arithmetic, but neither count predicts runtime by itself. This is distinct from `sr-55/inkling-postfit@a58063c75`, which *retains* post and replays pre in every eligible layer.

`prefix_kernel(module, start, end, pre_depth, post_depth)` now exposes the policies directly: for the 6-layer core `[3,9)`, select `(6,1)` for mixed, `(2,2)` for two whole blocks, or `(0,3)` for post-three. This utility is not included in either queued or staged training archive.
