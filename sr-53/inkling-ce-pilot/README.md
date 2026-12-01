# Compiled CE paired whole-step Inkling pilot (`53b289c`)

Builds on `sr-55/inkling-mix-pilot@7d6ed37` (train-only harness, MuonH, model) and `sr-53/inkling-indexed-ce@70cc17e` (indexed inner chunk). Same unmodified scoring model as the former. Both arms use the same explicit BF16 CE side buffer, returning a FP32 head gradient through autograd for DDP; they differ only in the inner subtraction. This is **not** a comparison with the parent pilot's autograd CE. From scratch, same samples, no adaptation. The single dev score cannot distinguish arms.

On CUDA both inner functions use `torch.compile(fullgraph=True,dynamic=False)`. At the first update on each rank, compare scalar and full BF16 buffer for first and last chunk at production head width; abort instead of timing if unequal. Warm both paths, then measure only complete blocks of 4 reference / 8 indexed / 4 reference steps, synchronizing via the clock and recording the maximum rank time. Training inference wrapper and loader experiments are not bundled. Trainer targets 540s from entry, not a guarantee of ≤900s total including initialization, saving, and judge time. Production T2048/rank, full source vocabulary. Compile time consumes wall budget. No H100 timing yet.

## Reproduce CPU validation

Set `D` to this experiment directory, `R` to a fresh output directory. Use an available loopback port for each launch:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES=''
for arm in mixed control; do
  opts=(); if [ "$arm" = control ]; then opts=(--reference-only); fi
  python -I -B -m torch.distributed.run --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29553 --nproc-per-node=2 "$D/train.py" --cpu-smoke --data /data --out "$R/$arm" "${opts[@]}"
done
python -I -B "$D/check_replay.py" "$R/mixed" "$R/control"
```

Both 18-step runs used real `/data/train` tokens, reduced trunk D32/T32 and full V128256, eager CPU kernels. All losses and all 337 tensors (8,448,256 elements) matched. Eight timed steps/arm. Mixed reference/indexed rates 2.150/2.088 steps/s; control with both labels executing reference 2.347/2.335. No CPU whole-step improvement. Only the first and final chunk are explicitly cross-checked on the first GPU batch; CPU parity is not CUDA parity.

Archive only `train.py model.py optim.py paired_ce.py indexed_ce.py`; no test outputs, tokenizer or weights. Prepared, not submitted.

## CPU multi-chunk crossover (diagnostic only)

`python -I -B check_multichunk.py` runs disposable pilot copies, T258/257 next-token targets per rank (one full 256-row chunk and one single-row tail), full V128256, D32, seed 11, two Gloo ranks, real train tokens. Both chunks are explicitly checked on the first batch. Training uses the same 18 updates in three processes per rank: mixed ABBA, reference-only control, then mixed BAAB (timed assignments complemented, warmups unchanged). All 18 rank-0 scalar losses and 337 final model tensors match across trajectories. No checkpoint or data-derived file is packaged.

The exploratory mixed/control pair gave 0.661/0.830 and 0.811/0.849 reference/indexed-label steps/s; that control also favored the indexed label despite running reference. In the fresh crossover, mixed ABBA gave 0.834/0.944, reference-only 0.851/0.837, mixed BAAB 0.855/0.962. Comparing *identical input and step number* across the two mixed runs, median reference/indexed complete step time was 1.121×; indexed was faster on 16/16 pairs. One timed cycle per trajectory; these are not independent benchmark replicates. Unlike the earlier T32 replay, this supports an eager CPU whole-step gain at this geometry. No inference about compiled CUDA timing, dev BPB or end-to-end job time. The five GPU archive sources remain at d5ae274.
