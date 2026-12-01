# Reuse the Inkling loss chunk's private float logits as scratch?

Preregistered #0cf1b6c. Builds-on: owner `inkling_2_mini` (`train.py` and `model.py` digests verified in `check.py`), `sr-56/inkling-indexed-ce@ca328c7b` (paired-update fixture). This is *not* stacked with the indexed CE: both arms use dense one-hot subtraction. Candidate evaluates loss and gathers the target before overwriting its local float logits with shifted logits, probabilities, and weighted residuals. Copy to the existing BF16 gradient buffer casts on write. No change to chunking, projection ordering, normalization or head gradient side-buffer. This helper is for the owner's custom-autograd forward, not a generic differentiable loss function.

For a standalone 257-row, V4096 single chunk, positive per-event **self CPU memory allocations** decreased from 42,114,353 to 23,166,257 bytes (~45.0%) on both seeds. This is cumulative allocation volume, *not* peak/live memory, allocator-reserved bytes, or device traffic. The full N×V BF16 gradient buffer remains. Profiling was outside timing; CPU activities only (this host's GPU discovery reported code 35, not a CUDA measurement).

| Seed | 257×4096 chunked head incl backward, paired ratio | Full update paired ratio | Original / scratch steps/s | Faster full updates |
|---|---:|---:|---:|---:|
| 56 | 0.984x | 0.843x | 1.238 / 1.000 | 1/8 |
| 57 | 0.584x | 0.923x | 1.102 / 0.949 | 3/8 |

Ratios are medians of paired original/candidate seconds. Steps/s use reciprocals of separate arm medians. Full updates include 6 reduced layers, width 64, activation checkpointing, alternating 2/3 passes, actual chunked CE and MuonH/Adam. Same seeded train crops with IDs modulo 256 in both arms. All 16 pairs matched loss, all gradients, all parameters and serialized optimizer state exactly after every update. Separate head fixtures cover zero/fractional weights, repeated targets and chunk tails. No dev evaluation or from-disk weights. **Keep the owner implementation**: lower eager allocation volume did not improve complete-update throughput, and neither arm was measured under torch.compile on H100.

Reproduce from a neutral directory (the harness checks both trainer hashes and supplies `scratch_ce.py` on its import path):

```sh
owner=/opt/start/arch/inkling_2_mini
tmp=$(mktemp -d /tmp/inkling-ce-scratch-XXXXXX)
cp "$owner/train.py" "$tmp/"
git -C "$tmp" apply "$d/trainer.patch"
for s in 56 57; do
  NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB "$d/check.py" "$owner" "$tmp/train.py" "$s"
done
```

`d` is the absolute experiment directory. For direct integration only in a separate recipe, copy the helper beside the patched trainer. The experiment neither changes nor submits fasttag.
