# Inkling scoring checkpoint loader: avoid allocating the model twice

Issue `a9ec971`; owner `arch/inkling_2_mini/model.py` (`e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`). Construct the module on the meta device (shapes only), load the whole saved state once on the target device, verify native dtypes and assign its storage. No memory mapping or lazy file access requested. Based on PyTorch's *Tips for Loading an nn.Module from a Checkpoint*. No training or scoring algorithm change.

For the supplied **untied** native model, use `meta_load.load(M, out_dir, device)` instead of `M.load(out_dir, device)`, with `M` the original model module. To integrate within `model.py`, call the helper with `sys.modules[__name__]` in place of `M`. Use before creating optimizers, only for a complete native state dict, never to load an unrelated or pretrained checkpoint. Do not use for a model with required nonpersistent buffers on meta or assume preservation of aliasing in a different architecture. Constructor RNG consumption is not promised to match; the Inkling scorer is deterministic.

## Reproduce

PyTorch 2.10.0, CPU only. Set `M` to the supplied Inkling directory and `SMALL` to the local seed-0 mixed smoke checkpoint from `sr-53/inkling-ce-pilot@d5ae274` (D32/full vocabulary, 18 distributed steps). No dev reads or weights shipped.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
R=$(mktemp -d)
python -I -B check.py "$M" fixture "$R/full"
for ck in "$SMALL" "$R/full"; do
  for arm in reference meta meta reference; do python -I -B check.py "$M" "$arm" "$ck"; done
done
```

Each arm is a fresh interpreter, same files (normal OS caching, not cold disk). Measured from entry to the loader through the first logits, including tokenizer deserialization and a Unicode roundtrip, excluding executable startup/imports. Peak RSS is the whole-process high-water mark up to first logits. Full fixture uses the actual D512/V128256 owner config freshly initialized for this test, **not trained**. On both fixtures hashes of all 337 saved tensor values and first logits were identical; repeat-call exact. On the trained small fixture, four additional SGD updates after loading had identical losses and final parameter bytes. Not an RNG equivalence test for stochastic training.

| Fixture / order | Load s, ref → meta | Load + first logits s | Peak process MiB |
|---|---:|---:|---:|
| D32, forward pair | 0.543 → 1.287 | 0.615 → 1.359 | 722.5 → 743.7 |
| D32, reverse pair | 0.539 → 1.289 | 0.613 → 1.359 | 722.3 → 743.7 |
| D512, forward pair | 1.536 → 1.514 | 1.750 → 1.749 | 1831.3 → 1388.9 |
| D512, reverse pair | 1.542 → 1.657 | 1.755 → 1.872 | 1831.6 → 1380.4 |

At D512 the CPU process peak fell by **442–451 MiB**; time to first logits did not consistently improve. At D32 the meta path was slower and had a higher peak. Consider only for a memory-constrained load; no H100 measurement, training throughput or dev score claim. No modification to the queued job or prepared CE pilot.
