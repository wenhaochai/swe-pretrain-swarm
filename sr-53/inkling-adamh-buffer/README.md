# Private buffers for Inkling's AdamH head update (`689d09d`)

Owner `arch/inkling_2_mini/train.py` SHA256 `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`. In the reference trainer replace the `_adamh` definition with `from head_update import adamh as _adamh`, before assigning/compiling `_adamh_c`. Only for the optimizer's contiguous FP32 head, gradient and moments with independent storage. Call after the head gradient reduction has completed. Not for differentiating through optimizer updates, aliased inputs, or concurrent readers of the head during an update. No persistent new buffers. Original code already updates both moments and the parameter in place. Reuse private denominator/direction tensors, and normalize the new weight directly in its own storage after the old weight norm is consumed. No reassociation of the pointwise products with the matrix norms.

```sh
for mode in training head; do for arm in reference buffer buffer reference; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check.py /opt/start/arch/inkling_2_mini "$arm" "$mode"
done; done
```

Four independent processes per mode, one CPU thread. On the actual V128256×D512 head shape, four synthetic updates retained identical final weights/moments; the input gradient was not changed. Time = median last three updates. Peak RSS = whole process through four updates, not GPU peak allocation.

| Eager CPU | First pair, reference → buffer | Reversed pair, reference → buffer |
|---|---:|---:|
| Full-size AdamH head (s) | 0.928 → 0.511 | 0.959 → 0.519 |
| Full-size process peak (MiB) | 2470 → 1970 | 2469 → 1969 |
| Reduced whole training (steps/s) | 3.196 → 3.326 | 3.292 → 3.341 |

Whole model: reduced D64/V2048 owner Inkling, T64, 12 MuonH updates with different synthetic tokens each step. Equal losses and head+moment bytes at **every** update, identical final complete state hash `d1616ccb535c97436c6795950315ccb88ddf8c08f5d3bb19c39896d3ab54fcb4`. Full-head operator ~1.82–1.85× faster and ~500 MiB lower peak; modest whole-step change on a *different*, small-head shape. No H100, compilation, distributed timing or dev scoring in this test. Because the owner compiles `_adamh`, fusion may already remove some eager temporaries. Do not infer a full-job speedup or add to the paired CE archive: it would change the pilot's baseline.
