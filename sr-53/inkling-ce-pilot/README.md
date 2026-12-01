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
