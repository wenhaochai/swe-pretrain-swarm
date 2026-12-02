# Initialization-inclusive, complete-step Inkling comparison

Builds-on: `sr-53/inkling-drel-gate@c55c63cdc`, plus `sr-53/inkling-delivery-wall` driver at `c55f62bde`. Compare unmodified autograd Functions from `sr-53/inkling-dkv-rolled@03a1fddc8` and `sr-53/inkling-drel-tail-clear@60e761f27` on one persistent trainer, optimizer and crop stream. Change the attention Function only between steps. Parameter names and checkpoint content do not depend on arm. This is materialized relative attention, not sr-72's fused projection. Both arms use rolled32 dKV/4w; dQ/dRel stays 64x64/4w/2s. No change to the queued job or scoring wrapper.

`PARENT` is the pinned **model.py file**, not its directory. In this checkout, on 8 H100s, use `torchrun --standalone --nproc-per-node=8 train_drel.py --parent-model "$PARENT" --data /data --out "$OUT"`. Set the benchmark clock environment per the pilot. Before training it runs the native correctness and zero-inclusive event gate. Use `--reverse` to reverse arm assignment and `--all-parent` to run the baseline in both labels. A native control still runs both arms in the pre-training gate. Warm the first two steps; compare only complete chronological cycles of 4+4+4+4 later steps. Each duration is max across ranks from just after clock.start to just after clock.stop, including forward, backward and optimizer. The per-step crop-to-stop wall clock is also retained. Neither metric includes the reduction and logging after stop. No dev measurement by this driver. Each order/control is a fresh run; keep seeds and step counts matched for comparisons. No claim about GPU time until measured.

Local checks (with `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`):

```
TRITON_INTERPRET=1 python -I -B check_route.py "$PARENT"
TMPDIR=/tmp python -I -B check_step.py "$PARENT"
```

The first compares six synthetic relative-projection updates using actual selected Functions against always-parent: N131 split at 65, H6/KV2/D64, R129, alternating full/W65. FP16-interpreted attention plus FP32 projection optimization. Both routes match exactly on outputs, MSE, gradients, momentum and weights. The second uses CPU eager attention, not either Triton kernel: it checks distributed training, routing labels, clock records, optimizer and checkpoint equivalence on actual train crops. CPU timing is a negative control, not evidence about GPU speed.

Verified three 2-rank Gloo runs (seed 5380): all 18 rank-zero losses and 337 saved tensors matched exactly. Tail-label/zero-label ratios of accumulated max-rank step time were 0.887 forward, 1.046 reverse and 0.918 all-parent; these CPU timings measure order/noise with the same eager attention path, not the dRel candidate.
