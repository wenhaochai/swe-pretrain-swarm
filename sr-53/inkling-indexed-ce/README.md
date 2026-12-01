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

### Full-vocabulary CPU operator check

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_compiled.py "$PILOT_DIR" eager-control` imports the two kernels from `sr-53/inkling-ce-pilot@d5ae274`. N256/V128256/D64, uniform loss weights as in the pilot, BF16 hidden/head, five deterministic synthetic batches, repeated last-vocabulary targets. Each batch requires exact equality of the scalar and all 32,833,536 BF16 gradient entries. Two fresh processes passed. Four warm samples/arm in balanced order: reference/indexed medians 0.532/0.398 and 0.530/0.401 seconds (1.34× and 1.32×). Individual indexed samples included a 0.843 s outlier. This is eager CE operator time, not optimizer steps or dev BPB.

For CPU Inductor use the same command without `eager-control`, with a new `TORCHINDUCTOR_CACHE_DIR` and `TORCHINDUCTOR_COMPILE_THREADS=1`. Here the first reference compile failed before any result: `InvalidCxxCompiler: No working C++ compiler found in torch._inductor.config.cpp.cxx: (None, 'g++')`. No compiler was installed, no compiled parity or speed is claimed, and the prepared CUDA pilot archive is unchanged. First-call timing is per function in a shared process/cache; it is not two independent cold startups.

### Private logit scratch vs the indexed kernel

`scratch_ce.py::ce_chunk_scratch` is an alternate inner chunk for explicit CE only: after computing the loss, reuse the private FP32 logit matrix for probabilities and weighted gradients, then copy directly to the independent BF16 side buffer. Does not modify the inputs. Not a differentiable autograd CE replacement. The baseline here is **already indexed**, not one-hot.

Run `check_scratch.py /opt/start/arch/inkling_2_mini ARM MODE` in fresh processes, `ARM=indexed scratch scratch indexed`, once per `MODE=operator training`. Run `check_scratch_pair.py` separately. Use the same single-thread CPU flags as above. Full-shape operator N256/V128256/D64: same six weighted losses and complete buffer digests for all arms. Peak whole-process RSS was 967/779/779/966 MiB. Median warm kernel times were 0.402/0.321/0.322/1.202 s; do not attribute the unusually slow last process to the operator. Alternating execution order on identical batches within a process gave 8/8 scratch wins, median indexed/scratch time **1.253×** (range 1.239–1.260), with exact scalar and full buffer equality.

Reduced D64/V2048 whole Inkling SGD: all 12 losses and final parameter bytes matched. Complete median step times were 0.273/0.283/0.281/0.265 s in the same arm order: scratch was **slower** on both pairs. The ~188 MiB process peak reduction is an eager CPU full-head-chunk result, not a GPU allocator or full-training memory measurement. Keep as a memory option; do not fold into the compiled one-hot/indexed pilot or claim better dev BPB.

## Two-rank scratch-buffer crossover at full vocabulary

Run `python -I -B check_scratch_ddp.py "$PILOT_DIR"` with `sr-53/inkling-ce-pilot@497fefbc`. Uses a disposable copy: the pilot's `reference` label means indexed CE here, and its `indexed` label means scratch CE. The reference-only control uses indexed CE throughout. Seed 11, two CPU/Gloo ranks, real train tokens, D32/V128256/T258, 257 targets per rank, 18 MuonH updates. Each timed pair compares the same step and tokens in complementary mixed runs, excluding two warmups. All rank-0 losses and all 337 final model tensors (8,448,256 elements) matched across three trajectories.

| Complete CPU steps/s | Indexed label | Scratch label |
|---|---:|---:|
| Mixed ABBA | 0.213 | 0.227 |
| All-indexed control | 0.215 | 0.218 |
| Mixed BAAB | 0.223 | 0.241 |

Median paired indexed/scratch step-time ratio **1.080**, with scratch faster on **15/16** matched steps. The all-indexed control also favored the scratch label slightly. This is one timed cycle per trajectory, not 16 independent runs. Unlike the small V2048 SGD diagnostic, this geometry shows an eager complete-step benefit. Absolute CPU rates differ substantially from the earlier one-hot/indexed replay; do not chain those rates or infer CUDA or end-to-end dev performance. No GPU archive change.

### Full-width gradient projections: measure more than the CE kernel

`check_head_grads.py "$PILOT_DIR" ARM` with the CPU flags above, `ARM=reference indexed scratch scratch indexed reference` in fresh processes. Pinned pilot `d5ae274`. Synthetic BF16 D512 hidden and V128256 head; alternate N256 and N255 three times (the shapes at T2048 with 2047 targets), with uniform weights and global scale 1/2047. Report median of the last two visits per size, excluding hashing. Time includes CE and the two pilot-shaped **single-chunk** gradient projections `g @ W` and `(g.T @ h).float()`. The pilot actually projects the complete multi-chunk buffer, so summing these times would be wrong. The BF16 head is already materialized. No trunk, optimizer or collective is timed.

| Fresh process | Full head seconds (N256 / N255) | Whole-process peak MiB |
|---|---|---:|
| One-hot | 15.703 / 14.135 | 1197 |
| Indexed | 18.163 / 19.072 | 1016 |
| Scratch | 15.119 / 13.493 | 1016 |
| Scratch | 16.346 / 17.360 | 1015 |
| Indexed | 15.859 / 14.391 | 1013 |
| One-hot | 13.523 / 13.064 | 1203 |

All six scalar losses and hashes of the complete BF16 CE buffer, BF16 hidden gradient and FP32 head gradient matched across all arms. Both indexed variants used ~181–190 MiB less peak process memory than one-hot, but scratch showed **no further peak saving** over indexed here. Neither variant consistently beat one-hot in projected-head time. Results are CPU measurements, not a prediction of H100 memory or latency.
