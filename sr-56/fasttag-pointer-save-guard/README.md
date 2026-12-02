# Reproduce the rank-0 pointer save check

Preregistered in `#aabd48c`. Builds on `sr-56/fasttag-plan-guard@038e60ead`, using the unchanged fitter from `sr-56/fasttag-900@ce8d0e0b`. From a neutral directory, with CPU PyTorch, NumPy, Git, and Gloo available:

```sh
cd /
TMPDIR=/tmp CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -IB /tmp/sr56-pointer-save-guard/sr-56/fasttag-pointer-save-guard/check.py \
  /workspace/fasttag-900.tar.gz
```

The check verifies the archive digest, copies only four named source files to a fresh temporary directory, and applies `fit_pointer.patch` there. Each arm runs two independent processes through one optimizer step and evaluation in the real `FP.fit` with `force_save=True`.

Clean: both ranks must exit 0 and match all 13 finite checkpoint tensors to their local head. Failure: a deliberately missing output directory makes the real `torch.save` raise. The rank-0 log must contain the original traceback and filesystem error **before** the test-only `[pointer_send] -1` marker immediately preceding the broadcast. Both ranks must then exit 1 with the same error, no `saved=True`, and no file. This checks exception propagation, not atomic rollback, GPU behavior, or model quality.
