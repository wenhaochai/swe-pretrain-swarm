# Vocabulary-slab replay preserves reduced Inkling updates, but costs time

Builds-on: owner Inkling-2-mini and `sr-56/inkling-stream-ce@bf6dac89` (test design and negative control; patches are not stacked). Preregistration #2e3b0fd. The row-streamed control rounded each partial head gradient before summing. This variant instead computes the hidden gradient in ordinary row blocks across **all vocabulary entries**, saves the FP32 log-normalizer per row, then regenerates the BF16 logit gradients a slab of vocabulary entries at a time. Each head-gradient entry is now reduced over **all rows in one product**. It adds a logits matrix multiply, probability reconstruction, and a second read of the head. The patch is an eager diagnostic; it does not use the owner's optional compiled CE function.

With N rows, V tokens and row chunk C, the two phases store their BF16 logit-gradient tiles successively: at most `2*max(min(C,N)*V, N*S)` bytes for that tensor, `S=max(1,min(V,floor(C*V/N)))`, vs `2*N*V` for the owner's tensor. At N=65,536, V=128,256 and C=8,192, this is one eighth as many bytes for that tensor. NOT measured peak memory: replay includes FP32 logits and expression temporaries, boolean target masks, a shared FP32 row log-normalizer and weights/adjoints. Backend matmul algorithm choices can also differ across shapes, devices or precision modes.

Two seeds, single-thread eager CPU. Loss, hidden gradient and full head gradient matched in all 8 fixture comparisons, including masked, weighted and irregular final row and vocabulary tiles. From-scratch six-layer width-64 checkpointed Inkling, train-only crops, eight ordinary MuonH updates per seed. At all 16 update comparisons, loss, unclipped head gradient, post-step gradients, parameters and optimizer state matched exactly. The earlier row-stream implementation differed immediately on the same reduced update design.

| Seed | N257 V4096 chunk64 CE forward/backward median paired owner/replay | Full reduced update median paired owner/replay |
|---|---:|---:|
| 56 | 0.958× | 0.947× |
| 57 | 0.831× | 0.911× |

Below 1 favors owner. Six measured alternating pairs after two untimed-for-summary pairs for head timings; eight alternating update pairs, including diagnostic pre-clip head clone. Retain the original for speed. Consider replay only if memory actually prevents a useful device configuration, with compiled CUDA parity and peak allocation measured there. No device, production compilation, distributed training or BPB result.

Reproduce outside exports (`d` is this directory):
```sh
owner=/opt/start/arch/inkling_2_mini
t=$(mktemp -d); cp "$owner/train.py" "$t/train.py"; git -C "$t" apply "$d/train.patch"
for seed in 56 57; do NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB "$d/check.py" "$owner" "$t/train.py" "$seed"; done
```
