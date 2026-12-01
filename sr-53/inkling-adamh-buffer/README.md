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

## Two-rank real-token replay

`python -I -B ddp_replay.py /path/to/sr-53/inkling-ce-pilot` (pilot commit `d5ae274`). Uses a disposable copy of the harness, fixes CE to reference on every step, and changes only the head update. Seed 0, two CPU/Gloo ranks, `/data/train`, full vocabulary, reduced D32/T32; 34 updates with two warmups and two complete 16-step ABBA cycles. A reference-only run executes the same labels with the original operator throughout. Timing includes synchronized forward, backward, and optimizer, not startup or data reads. No modification to the staged GPU archive.

Both runs had identical rank-0 loss traces and all 337 final model tensors. Final head weights and both AdamH moment buffers were byte-equivalent by tensor equality across both runs and ranks. Mixed reference/buffer: **2.213/2.321 steps/s** (4.9% within-run gain, 16 timed steps per arm). Per-cycle median step times reference → buffer: **452.3 → 432.6 ms** and **448.9 → 427.5 ms**. Reference-only control by identical labels: 2.382/2.374 steps/s. The separate control was faster overall, so do not use across-process absolute rates to attribute a speedup. This is a two-rank eager CPU result, not an H100 prediction.

### Longer-context crossover

Append `--cross` to `ddp_replay.py` to run seed 7 at T128 (256 global tokens/update) instead of seed 0 at T32. Three otherwise matched 34-update trajectories: mixed ABBA, reference-only control, mixed BAAB. Complementing the operator assignment means each of the 32 non-warmup steps sees the same tokens and step number under both operators. Each process still has its own runtime noise.

| Within trajectory | Reference steps/s | Buffer-label steps/s |
|---|---:|---:|
| Mixed ABBA | 1.305 | 1.343 |
| Reference-only (both labels run original) | 1.350 | 1.327 |
| Mixed BAAB | 1.367 | 1.404 |

Median paired reference/buffer step-time ratio **1.029**, by cycle 1.029 and 1.023. Only 17/32 individual pairs favored the buffer; the small timing benefit is not universal. All three rank-0 loss traces and final model tensors, and all six final head/moment snapshots, matched exactly. This is a second geometry **and** seed, not an isolated context-length ablation. It supports equality and a modest eager CPU gain, not a compiled H100 or dev BPB claim.

### Scratch reuse inside Muon Newton–Schulz

`muon_scratch.newton_schulz(G, steps=5, eps=1e-5)` leaves the FP32 input stack untouched. The normalized iterate is private, so after the two products using it finish, scaling and summing can update that iterate in place. This changes neither the GEMM dimensions nor the order of rounding in the elementwise polynomial on the tested CPU.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_muon_scratch.py /path/to/sr-53/inkling-ce-pilot` (comparison checkout `13e1add5`, whose model/optimizer match `d5ae274`). All iterates after 0 through 5 rounds were equal on eight batches at each shape, including a zero matrix. Median paired reference/scratch time ratios at `[12,32,64]`, `[8,128,512]`, `[2,512,512]`: **1.056×, 1.459×, 1.150×**. Single CPU thread, eager, no allocator peak or CUDA measurement.

Two complementary ten-step D32/T64 trajectories on real train tokens used identical initialization and token batches. All ten losses and final model, Muon buffers and head-moment digest matched. After excluding two warmups the matched complete-step ratio was **0.985×, only 4/8 wins**. No demonstrated whole-step benefit at this shape; leave the staged pilot alone.

### Stock D512 matrix group

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_stock_muon.py /path/to/sr-53/inkling-ce-pilot` (pilot sources `13e1add5`). Boundary adapted from `sr-56/inkling-norm-scratch@51a60d00`: only the Newton–Schulz function changes, not `norm_preserving`. Stock twelve layers, all 208 Muon matrices (22,663,168 elements); vocabulary reduced to 256 only for unused head/embedding. Identical synthetic gradients each paired update; end timing at the wait for the head group. All block weights and momentum buffers matched after each of five updates.

Seed 5324, alternating arm order, first pair excluded. Reference/scratch elapsed seconds by pair: 35.21/28.10, 32.71/26.10, 36.81/30.11, 30.60/23.30. Median paired ratio **1.253×**, scratch faster 4/4. Corresponding process seconds 3.124/2.835, 3.072/2.774, 3.059/2.802, 3.066/2.737. Wall times were roughly ten times process times: the direction reproduced for this phase and seed, not a transferable 25% whole-step improvement. Excludes forward/backward, AdamH head, Adam embedding, data, scoring. No change to staged GPU pilot.

### Independent seed and identical-kernel control

Repeat `check_stock_muon.py` with `--seed 5325 --reverse` (opposite order to 5324); separately append `--control` so both labels use reference Newton–Schulz. Same full block shapes, one excluded warmup plus four alternating pairs. All 208 matrices and their momentum buffers matched after each paired update in each completed run. The combined command hit its time limit after the mixed run completed and before the final control pair. The reported A/A is a fresh complete control from initialization; partial measurements were not pooled.

| Seed 5325 | Median paired wall ratio | Label 1 faster | Median paired process-time ratio |
|---|---:|---:|---:|
| Reference / scratch | 1.140 | 4/4 | 1.098 |
| Reference / reference | 1.289 | 2/4 | 0.998 |

Mixed seconds (reference/scratch): 22.90/22.19, 28.60/24.31, 28.61/25.90, 29.40/23.41. Completed A/A: 29.20/29.39, 31.30/19.31, 28.20/17.79, 28.10/28.79. Two large outliers made the A/A median paired ratio appear larger than the mixed gain despite identical code. Scratch saved process time in every mixed pair, but this four-pair test cannot resolve the *magnitude* of an elapsed-time gain. The earlier 1.253 ratio should not be used for GPU budgeting. Keep the staged pilot unchanged.

### How much of a reduced full-vocabulary step can the block optimizer affect?

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_phase_share.py /path/to/sr-53/inkling-ce-pilot` (source `13e1add5`). Seed 5326, same six train offsets at T64 and T258, D32/V128256, unmodified reference MuonH, parent checkpointed CE. Compare instrumented and uninstrumented trajectories at each T: all six losses and final full model/optimizer digests matched. Sum elapsed and process times across the final four instrumented updates; data preparation and document boundaries precede the timer. The existing optimizer wait callbacks delimit phases on this synchronous CPU, not on an asynchronous GPU.

| T | Forward/backward + optimizer entry wall s | Muon wall s | AdamH head wall s | Other Adam wall s | Muon wall / CPU share |
|---:|---:|---:|---:|---:|---:|
| 64 | 5.882 | 0.294 | 1.086 | 0.637 | 3.73% / 3.04% |
| 258 | 11.337 | 0.243 | 0.603 | 0.410 | 1.93% / 1.25% |

Even removing the **entire** block-matrix optimizer phase, holding other times fixed, could save at most the observed 3.73%/1.93% of these timed steps. Newton–Schulz is only part of that phase. Do not apply these fractions to D512/H100 or combine them with speed ratios from another shape. This is why the next GPU pilot targets cross-entropy rather than changing the optimizer.

### Combining block-matrix optimizer scratch buffers

`check_muon_factorial.py <pilot-source-dir>` (one CPU thread, `python -I -B`) times only the stock D512 block-matrix portion of `MuonH.step`, stopping at `wait('head')`. `matrix_norm_update.py` is copied unchanged from **sr-56/inkling-norm-scratch@51a60d00**. Pair that helper with this branch's `muon_scratch.newton_schulz` only for the block matrices, not the head. Seed 5344; four models received identical synthetic gradients on five successive updates. All 208 block matrices and momentum buffers were bitwise equal after every update. Each arm occupied each timing position once over the four post-warmup updates.

Median paired stock/candidate phase times (wall / process): scratch Newton–Schulz 1.131 / 1.161; scratch norm update 1.034 / 1.057; both 1.306 / 1.180. Both beat stock on all four measured pairs for both clocks. Against Newton–Schulz scratch alone, adding the norm helper reduced process time on only two of four updates. Evidence for the combination versus stock, not for a reliable incremental work reduction versus Newton–Schulz scratch. Synthetic gradients, one seed; not a complete optimizer/training step, CUDA result, or BPB measurement. Staged GPU pilot unchanged.
