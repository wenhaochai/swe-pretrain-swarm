# Negative result: shared padding in the Inkling static convolution

Issue `bde6bfe`. Starting from the owner `inkling_2_mini/model.py` (SHA256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`). `shared_pad.static_sconv` shares one zero-padded FP32 activation among three lagged views, padding the narrow boundary masks instead of each masked activation. Unchanged tap weights, boundary semantics and forward sum order. **Do not install as a training replacement**: the graph changes how gradients from the lagged views are added. No new GPU payload.

From this directory (CPU eager, single thread), pass the reference source directory to each test:

```sh
for k in 0 1; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check.py /opt/start/arch/inkling_2_mini "$k"; done
for k in reference compact compact reference; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_score.py /opt/start/arch/inkling_2_mini "$CHECKPOINT_DIR" "$k"; done
```

Single-op finite FP32/BF16 cases N=1,2,3,5,97,2048 with short documents: outputs and tap-weight gradients matched, input gradients did not. At N2048/C512, 32 of 1,048,576 BF16 input gradients differed (max 0.0078125); max FP32 difference 9.54e-7. Two processes, same seed. Reference → shared timings (ms), BF16, N2048/C512:

| | process 1 | process 2 |
|---|---:|---:|
| Inference | 8.47 → 7.18 | 9.63 → 7.79 |
| Forward + backward | 21.08 → 19.46 | 22.29 → 21.11 |

Reduced D64/V2048 Inkling, 10 SGD steps: maximum loss difference 0.06762 and all 337 final state tensors differed (max parameter difference 0.04991). Reference → shared training steps/s 3.58 → 3.61 and 3.22 → 3.67. Not an equal-loss speedup.

Inference-only cross: use the seed-0 mixed 18-step CPU checkpoint from `sr-53/inkling-ce-pilot@d5ae274`, D32/V128256. Trainer, original FP32 score head, and checkpoint held fixed. On three train excerpts at T128, all 822 token-bit values from 12 judge windows had identical bytes. All logits of the first full window had identical bytes too. Median complete scoring seconds, reference → shared: 2.784 → 3.454 and 2.547 → 2.590 (reversed order). Neither pair favored installing the change. Eager CPU only, no dev reads, H100 or compiled measurements.
