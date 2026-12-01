# Indexed target subtraction for the Inkling CE chunk

The reference computes `p - one_hot(target)` before writing a BF16 gradient side buffer. There is exactly one target column per row. Replace that one subtraction using gather/scatter on the private probability tensor; the rest of the chunk is unchanged. No new dependency, persistent state, or change to input sampling. Reference: `/opt/start/arch/inkling_2_mini/train.py`, SHA-256 `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`. Group D issue `2f592c3`.

Copy `indexed_ce.py` beside the trainer. In place of the `_ce_chunk` **definition**, before the trainer compiles it, use `from indexed_ce import ce_chunk as _ce_chunk`. Use only with Inkling's explicit `ChunkedCE` gradient-buffer interface (valid in-range integer labels, finite logits); this is not a general replacement for autograd CE. The reference can allocate an `N × V` int64 one-hot and convert it to float in eager mode. A compiler may fuse those allocations away already: do not infer compiled H100 time or peak memory from this CPU result.

## Reproduce

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check.py /opt/start/arch/inkling_2_mini`

Two independent single-threaded CPU processes; same synthetic rows for every arm. Forward scalar and explicit gradient buffer bitwise equal on 1×1, 19×33, 256×32768. Repeated/edge labels, zero weights and uneven CE chunks covered. Nine equal-step optimizer losses and all final parameter bytes identical for the full reduced Inkling loop (BF16, D=64, V=2048, T=64, SGD); checksum `e3a2d297411a9f798c23a44dd72db5d8788c702272a31a4d76fb93881809371b`.

| Eager CPU measurement | Process 1 | Process 2 |
|---|---:|---:|
| CE operator speedup, N=256, V=32768, D=64 | 1.467× | 1.358× |
| Full reduced training, reference steps/s | 3.090 | 3.517 |
| Full reduced training, indexed steps/s | 1.580 | 3.519 |

**No demonstrated full-step speedup.** The reduced whole-model test uses a much smaller head than the operator test, timings were variable, and this does not measure H100/compiled performance. Module published for controlled profiling, not recommended for default adoption or a standalone GPU submission.
