# Transposed backing storage for Inkling's full logit gradient

Builds-on: owner `/opt/start/arch/inkling_2_mini`; diagnostic from `sr-56/inkling-slab-replay@e7ae412c`, without its slab patch. Preregistered #e2e9d15. Change one allocation: allocate `[V,N]` and transpose for the logical `[N,V]` BF16 gradient. The head product now reads contiguous `g.t()`; row chunk writes and the hidden product use the transposed view. Same logical bytes, CE arithmetic, reductions and output dtypes. No claim about backend internal copies or peak memory.

On one CPU thread, 5 fixtures per seed (including partial final tiles, fractional and zero masks) matched the scalar loss, side-buffer head gradient and hidden gradient exactly. All 16 reduced complete updates matched losses, preclip head gradients, all post-step gradients, parameters and optimizer state. Windows taken from train tokens reduced modulo 256; 6 layers, D64, two 32-position windows, alternating 2/3 passes. These are diagnostics, not a lossless training tokenizer or a submitted model.

| Paired original/candidate wall | seed 56 | seed 57 |
|---|---:|---:|
| Complete head incl backward, N257 V4096 D64 | 1.043× | 1.690× |
| Complete head incl backward, N512 V8192 D64 | 1.114× | 0.677× |
| Complete reduced optimizer update, N64 V256 D64 | 0.785× | 1.192× |

Median of paired ratios, alternating arm order. Head timings exclude first two pairs; update timings include first update. Complete update includes gradient clearing, forward/backward, preclip head snapshot in both arms and MuonH. Timing sign did not reproduce across seeds on the largest head or complete steps: **keep the original layout**. CPU eager only, no NCCL, compiled CUDA, full device wall or dev score. No weights or fitted assets included.

Reproduce with `o=/opt/start/arch/inkling_2_mini`, `d` this experiment directory:

```sh
a=$(mktemp -d /tmp/layout.XXXXXX); cp "$o/train.py" "$a/train.py"; git -C "$a" apply "$d/train.patch"
for seed in 56 57; do TMPDIR=/tmp NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB "$d/check.py" "$o" "$a/train.py" "$seed"; done
```
