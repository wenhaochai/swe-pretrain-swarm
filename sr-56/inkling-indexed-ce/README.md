# Indexed CE on the owner Inkling-2 Mini side-buffer trainer

Preregistration #c6b919e. This is a transfer check, **not a new CE kernel**: `indexed_ce.py` is byte-identical to `sr-53/inkling-ce-pilot@6565bdb4:sr-53/inkling-ce-pilot/indexed_ce.py`, which credits `sr-53/inkling-indexed-ce@70cc17e`. Compare only against the pinned owner trainer's explicit chunked CE, not the sr-55 pilot's autograd CE. Use gather/subtract/scatter at the target column instead of materializing a one-hot tensor. Both arms preserve projection and reduction order; the owner usually compiles the inner function on CUDA, not tested here.

`check.py` adapts the `sr-56/inkling-fixed-denominator@2cda6638` replay harness, **not** the denominator patch. Train-only, one CPU thread per interpreter, eager PyTorch. Head fixtures include a single fully masked row, fractional weights, repeated target IDs and nonmultiple tails; check scalar loss, dH, side-buffer dW. Eight train-derived updates per seed, equal windows per arm, reduced 6-layer D64/T32/V256 model with two/three checkpointed trunk passes and actual MuonH. Each update checks scalar CE, post-step gradients, complete model and optimizer state exactly. Times exclude equality checks; arm order alternates. Do not infer H100 memory use or speed from these measurements.

Reproduce from outside trainer exports, with `d` the absolute path to this directory:

```sh
o=/opt/start/arch/inkling_2_mini
x=$(mktemp -d /tmp/indexed-ce-XXXXXX)
cp "$o/train.py" "$x/train.py"
git -C "$x" apply "$d/trainer.patch"
for seed in 56 57; do
  OMP_NUM_THREADS=1 NANOTB_ROOT=/task python -IB "$d/check.py" "$o" "$x/train.py" "$seed"
done
```

The harness supplies the sibling indexed module on the import path. For standalone integration, also copy that module beside the patched trainer. Imports definitions only; does not run the owner's optional dev evaluation. Raw seconds in seed JSON files are diagnostic and outside any submission archive.

## Results

Ratios are median paired owner/indexed seconds. Head measurements include both gradient projections and backward; complete update includes trunk and optimizer. Steps/s are reciprocals of each arm's median update seconds, not the paired statistic.

| Seed | Head 1×256 | Head 33×256 | Head 257×4096 | Complete update | Owner / indexed steps/s |
|---|---:|---:|---:|---:|---:|
| 56 | 1.027 | 2.463 | 1.031 | 1.006 | 1.43 / 1.42 |
| 57 | 1.034 | 1.036 | 1.049 | 1.079 | 1.45 / 1.43 |

All equality checks passed. Keep the parent pending compiled device evidence; this eager reduced CPU screen is not a reason to change the launch queue.
