# Keep the stock 64×64 dK/dV reduction width

`model.patch` applies to the owner's `/opt/start/arch/inkling_2_mini/model.py` (SHA-256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`). It rolls the dK/dV GQA loop and sets only that launch to eight warps and one stage. Credit: owner mini implementation; rolled GQA prior art `sr-72/d-inkling-attn@43e02d31`; fixed-width factor test `sr-53/inkling-dkv-rolled@03a1fddc8`; projection-update fixture `f69a56345`.

From the worktree root, using a writable temp directory accessible to git:

```sh
TMPDIR=/tmp TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B sr-53/inkling-dkv-fixed64/check_patch.py
```

The check applies the patch to a temporary copy, traces real custom Function dispatch, and compares matched FP32 K/V projection updates using FP16 interpreted attention. The 259-position synthetic fixture has two documents, alternates full and W65, and uses the same inputs within each pair (fresh inputs each step). Both arms launched 64×64 forward and dQ/dRel with four warps/two stages. Only dK/dV changed from four warps/two stages to eight warps/one stage. Across all six steps, the scalar losses, projection gradients, momentum buffers and updated weights were exactly equal. First/last synthetic MSE: 1.1199289560317993 / 1.1337970495224. Initial harness runs stopped before any comparison when git could not enter the default temp directory or `patch` was unavailable; the command above passed all six unchanged equality checks.

No native BF16 execution, CUDA timing, whole-model update comparison or dev score here. CPU interpretation does not model NVIDIA warp scheduling. This patch is not the 32×64 kernel in queued job 2. Use a matched native BF16 comparison and max-rank optimizer-step timing before promoting it.
