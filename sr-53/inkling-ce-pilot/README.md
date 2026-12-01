# Compiled CE paired whole-step Inkling pilot (`53b289c`)

Builds on `sr-55/inkling-mix-pilot@7d6ed37` (train-only harness, MuonH, model) and `sr-53/inkling-indexed-ce@70cc17e` (indexed inner chunk). Same unmodified scoring model as the former. Both arms use the same explicit BF16 CE side buffer, returning a FP32 head gradient through autograd for DDP; they differ only in the inner subtraction. This is **not** a comparison with the parent pilot's autograd CE. From scratch, same samples, no adaptation. The single dev score cannot distinguish arms.

On CUDA both inner functions use `torch.compile(fullgraph=True,dynamic=False)`. At the first update on each rank, compare scalar and full BF16 buffer for first and last chunk at production head width; abort instead of timing if unequal. Warm both paths, then measure only complete blocks of 4 reference / 8 indexed / 4 reference steps, synchronizing via the clock and recording the maximum rank time. Training inference wrapper and loader experiments are not bundled. Trainer targets 540s from entry, not a guarantee of ≤900s total including initialization, saving, and judge time. Production T2048/rank, full source vocabulary. Compile time consumes wall budget. No H100 timing yet.

## Reproduce CPU validation

Set `D` to this experiment directory, `R` to a fresh output directory. Use an available loopback port for each launch:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES=''
for arm in mixed control; do
  opts=(); if [ "$arm" = control ]; then opts=(--reference-only); fi
  python -I -B -m torch.distributed.run --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29553 --nproc-per-node=2 "$D/train.py" --cpu-smoke --data /data --out "$R/$arm" "${opts[@]}"
done
python -I -B "$D/check_replay.py" "$R/mixed" "$R/control"
```

Both 18-step runs used real `/data/train` tokens, reduced trunk D32/T32 and full V128256, eager CPU kernels. All losses and all 337 tensors (8,448,256 elements) matched. Eight timed steps/arm. Mixed reference/indexed rates 2.150/2.088 steps/s; control with both labels executing reference 2.347/2.335. No CPU whole-step improvement. Only the first and final chunk are explicitly cross-checked on the first GPU batch; CPU parity is not CUDA parity.

Archive only `train.py model.py optim.py paired_ce.py indexed_ce.py`; no test outputs, tokenizer or weights. Prepared, not submitted.

## CPU multi-chunk crossover (diagnostic only)

`python -I -B check_multichunk.py` runs disposable pilot copies, T258/257 next-token targets per rank (one full 256-row chunk and one single-row tail), full V128256, D32, seed 11, two Gloo ranks, real train tokens. Both chunks are explicitly checked on the first batch. Training uses the same 18 updates in three processes per rank: mixed ABBA, reference-only control, then mixed BAAB (timed assignments complemented, warmups unchanged). All 18 rank-0 scalar losses and 337 final model tensors match across trajectories. No checkpoint or data-derived file is packaged.

The exploratory mixed/control pair gave 0.661/0.830 and 0.811/0.849 reference/indexed-label steps/s; that control also favored the indexed label despite running reference. In the fresh crossover, mixed ABBA gave 0.834/0.944, reference-only 0.851/0.837, mixed BAAB 0.855/0.962. Comparing *identical input and step number* across the two mixed runs, median reference/indexed complete step time was 1.121×; indexed was faster on 16/16 pairs. One timed cycle per trajectory; these are not independent benchmark replicates. Unlike the earlier T32 replay, this supports an eager CPU whole-step gain at this geometry. No inference about compiled CUDA timing, dev BPB or end-to-end job time. The five GPU archive sources remain at d5ae274.

## Readout if the judge returns only a train-log tail

Save the decoded raw train stdout **from a single seed/run** as text (not the outer result JSON). Run `python -I -B read_timing_tail.py LOG`. Accepts this pilot's original arm schedule only, not the locally reversed crossover. Groups by absolute step: cycles start at 2, 18, 34, ... and all 16 labeled, finite step records must be visible. Fragmentary lines are ignored, duplicate/out-of-order step records and arm mismatches are errors. Reports the reciprocal median synchronized step duration per arm over the complete visible cycles. An empty rate map means *insufficient visible evidence*, not zero performance. A late log tail may omit valid earlier cycles; it cannot establish first-batch parity or official job success by itself. Use the harness result for official BPB and the full timing artifact if available.

`python -I -B check_timing_tail.py CPU_REPLAY_ROOT` checks the original two-rank mixed/control stdout against both saved `ce_timing.json` files. The exact trainer rates matched in both. Two-cycle fixtures made from those records exercise all 630 contiguous slices per arm, a missing interior step, fragmentary lines, duplicate and out-of-order records, unexpected labels, nonfinite loss, and zero duration. Repeated fixture rows test indexing only; they are not extra timing samples. This offline utility is not in the GPU archive.

## Do not substitute the pilot for the parent's checkpointed autograd CE

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_parent_ce.py` compares the exact loss expression from `sr-55/inkling-mix-pilot@7d6ed37` with the two pilot arms. Synthetic D32/V2048: at 31, 256, and 257 rows the pilot's one-hot and indexed arms matched exactly in scalar, dH and dW. Parent vs explicit dH also matched at these inputs. Parent vs explicit head-gradient differences were 0, 9, and **61,450 / 65,536** entries respectively (max abs 0, 4.77e-7, 6.01e-5). The parent differentiates each chunk's projection and accumulates head gradients; the pilot projects the assembled BF16 logit-gradient matrix once. Equal mathematical objectives are not equal finite-precision update rules.

Two full-V128256/D32 MuonH trajectories from identical initialization, six identical real train windows, T258, single CPU rank, no adaptation. Parent/indexed first losses 12.229933/12.229934, sixth losses 12.201519/12.226034. All 337 final model tensors differed (max abs 0.02622). This is an **equality rejection**, not an estimate of generalization or an arm-specific speed result. The frozen GPU pilot remains valid for its narrower one-hot-vs-indexed explicit-kernel comparison, not as a loss-equivalent replacement for the sr-55 parent. No change to the archive.

### Decompose the parent mismatch at the actual target-row count

`check_parent_reduction.py` (same CPU command as above) captures the autograd gradient at every chunk's BF16 projection output in the pinned parent loss expression. Two synthetic seeds, 2047 targets = seven 256-row chunks + 255, reduced V2048/D32. Compare original parent dW against projections of either captured parent gradients or explicit gradients. Counts are changed entries out of 65,536 head weights.

| Compared to parent dW | Seed 5309 | Seed 5310 |
|---|---:|---:|
| Explicit buffer, one projection (pilot) | 64,262 | 64,326 |
| Parent buffer, one projection | 64,263 | 64,327 |
| Parent buffer, reverse chunk order, FP32 sum of widened BF16 products | 0 | 0 |
| Explicit buffer, same reverse chunk reduction | 172 | 91 |

Chunk reduction explains most of the head-gradient discrepancy but fixing it alone does **not** recover parent parity. Even before the gradient projection the BF16 logit-gradient buffers differed at 54/47 entries, and dH differed at 2/3 entries across the two seeds; the largest dH difference was 2.98e-8. One seed had identical scalar loss despite different gradients. This isolates the issue at production **row count**, not production width or device. Related distinct parent-autograd cast-edge experiment: `sr-55/inkling-mix-pilot/tests/private_cast_edge.py`. No change to the one-hot/indexed GPU pilot.

### Preserve the parent graph, skip RNG snapshots only inside CE

`deterministic_ce.py::checkpoint_ce(h, weight, y)` implements the pinned sr-55 parent's per-chunk projection, widening, summed CE and division. Each weight cast still has its own gradient edge. The only change relative to the parent is `preserve_rng_state=False` on the deterministic CE checkpoint, not on the trunk; pass `True` for the reference. Do not disable snapshots for stochastic checkpointed functions.

Run `check_ce_rng.py forward` then `check_ce_rng.py reverse` in fresh processes using the CPU flags above. At N2047/D32/V2048, exact loss, dH, dW and unchanged CPU RNG state for both flags; median loss+backward reference/candidate 67.0/68.1 and 66.6/65.5 ms. At full V128256, D32/T258, seed 5312, single CPU rank and real train tokens, both complementary 10-update MuonH trajectories had identical losses, unchanged CPU RNG and identical final 337 model tensors (SHA256 `bb3e8a970f37eb9a654e841c6bfba2a7b6998656114962da4704d5f2c717d332`). Two warmups excluded. Median complete-step seconds by flag: 1.345/1.553 and 1.277/1.256. Matched by step, median reference/candidate ratio 1.026, range 0.716–1.225, candidate faster on 5/8. No reproducible speed gain. Keep the parent default; these tests do not establish compiled GPU behavior or dev BPB. Not in the staged pilot.

### Narrower parent CE checkpoint: retain BF16 projection outputs

`tail_checkpoint_ce.py::tail_checkpoint_ce(h, weight, y)` leaves the projection and private differentiable head cast outside the checkpoint, and checkpoints just native FP32 CE on each BF16 output. Identical per-chunk weight-gradient edges and summation order to `sr-55/inkling-mix-pilot@7d6ed37`. This avoids replaying projections but retains per-chunk BF16 head values and logits for backward. Not the explicit CE pilot.

Run `check_tail_ce.py ARM MODE` with the single-thread CPU flags above, fresh `ARM=parent tail tail parent` processes for each `MODE=operator training`. D32/V128256, 257 targets (256 + 1). Four synthetic loss/backward calls: all scalar losses and full dH/dW digests matched. Eight single-rank MuonH steps on identical T258 train windows: all losses and final model tensor bytes matched. Median time excludes first step, peak RSS includes the entire process.

| Measurement | Forward pair: parent → tail | Reverse pair: parent → tail |
|---|---|---|
| CE loss and backward | 1.588 → 1.184 s; 952 → 1013 MiB | 1.312 → 1.199 s; 941 → 1013 MiB |
| Complete optimizer step | 2.251 → 2.034 s; 1194 → 1260 MiB | 2.935 → 2.323 s; 1193 → 1258 MiB |

Tail saved 9.6%/20.9% complete-step time but cost ~65 MiB in peak CPU process memory. Rates varied between processes. A memory/speed tradeoff, not default-ready: production has eight chunks, and retaining eight D512/V128256 BF16 head casts alone represents ~1 GiB of tensor storage, not a measured GPU peak. No H100 or dev result and no archive change.

### One saved BF16 head value, separate gradient edges

`tail_checkpoint_ce(..., share_cast=True)` reuses one detached BF16 head **within the call**, while each chunk has its own `CastEdge` (from `sr-55/inkling-mix-pilot@74ebe7f3`). Never cache across optimizer steps or mutate the head during forward/backward. Not the same as sharing one differentiable cast. Default stays `False`.

`check_tail_storage.py`: N2047/V2048/D32, CPU, count unique storages saved during forward by shape, dtype and storage pointer. Separate/shared: head 8/1 storages (1,048,576/131,072 bytes); logits 8/8 (8,384,512 bytes both). Both matched parent loss/dH/dW exactly. This counts retained tensors, not allocator peak. At production width and vocabulary the seven eliminated BF16 head copies would represent 876.75 MiB if the same storage pattern holds; the 500.75 MiB of retained logits would remain. Neither is measured H100 memory.

Using `check_tail_ce.py ARM training` with the same flags/fixture as above, fresh `parent tail shared shared tail parent` processes: median complete step seconds 2.513/1.405/1.311/1.178/1.182/1.308; peak RSS MiB 1176/1259/1259/1251/1263/1193. This two-chunk case eliminates only one small head copy. Relative to tail alone, incremental time/RSS benefit is small or absent in one pair; both tail variants peaked higher than the original parent. All six runs matched all eight losses and complete final model bytes. No change to the staged explicit CE comparison.

### Bound retained projection chunks

`bounded_ce.py::bounded_ce(h, weight, y, keep)` retains at most `keep` leading 256-row BF16 projection outputs and fully checkpoints projection+CE thereafter. `keep=0` dispatches to parent CE. For positive `keep`, all chunks share one immutable BF16 head value for this call, with private cast gradient edges. The cap is on retained logits, **not total memory**.

`check_bounded_ce.py` (single-thread CPU flags above) at N2047/D32/V2048: K=0/1/4/8 retained 0/1,048,576/4,194,304/8,384,512 logit bytes by unique saved storage. Loss, dH and dW were identical to parent for every K. Median loss+backward time without storage hooks: 178/172/177/189 ms, respectively; retaining more wasn't uniformly faster.

`check_tail_ce.py ARM training514`, fresh `parent bounded bounded parent` processes: V128256/D32, T514 (513 targets), `bounded` = K1. Every one of eight real-token MuonH losses and all final model bytes matched across all processes. Median complete step times 5.976/4.083/8.599/12.909 s; peak process RSS 1416/1484/1459/1404 MiB. K1 was faster in both pairs at an extra 55–68 MiB, but **both arms' absolute timings varied by over 2×**; do not extrapolate a production speedup. The comparison also includes shared weight casting, not only logit retention. At V128256 a full retained BF16 tile is 62.625 MiB; K1 would retain one, not all eight. No H100, official dev, or GPU archive change.

### Isolate retaining one tile from sharing the head cast

Pass `share_cast=True` or `False` explicitly to `bounded_ce` to vary it independently of `keep`. Omitting the keyword retains the previous behavior (share only if `keep>0`). `check_ce_factorial.py`, same single-thread CPU flags, measures full CE forward and backward at N513/V128256/D32. Four different synthetic input batches, each seen by all four arms, balanced for order and position after a discarded warmup batch. Scalar loss, dH and dW were exact across all arms on every batch. The default `check_bounded_ce.py` storage/equality checks also still pass.

| Median loss+backward (s) | Fresh head cast | Shared head value, private edges |
|---|---:|---:|
| No retained logit tile | 1.307 | 1.298 |
| One retained logit tile | 1.195 | 1.183 |

Matched-input median speed ratios for retention were 1.094× with fresh casts and 1.099× with shared casts, both 4/4 wins. For sharing at fixed retention: 1.008× at K0 (3/4 wins), 1.013× at K1 (4/4). Combined 1.103× (4/4). Thus most of the measured operator gain at this shape came from avoiding a replayed projection, not from sharing the cast. Four within-process rounds, not a confidence interval, whole-step or H100 estimate. No GPU archive change.

### Does retention alone improve complete steps?

`python -I -B check_retention_step.py` runs three fresh single-thread CPU processes, T514, D32/V128256, seed 5319, single rank, real train tokens. Always use fresh head casts. Compare fully checkpointed parent vs K1 (one retained projection) in complementary ABBA/BAAB assignments; the all-parent control executes the same labels as ABBA. Time trunk, CE, backward and MuonH, excluding data reads; discard the first two of ten steps. All ten losses and the digest of all final model parameters matched in all three runs.

Median seconds by parent/K1 label: ABBA 2.693/2.387, all-parent control 4.154/4.016, BAAB 3.492/3.528. Matching by step number and tokens across the complementary runs gave a median parent/K1 time ratio of 1.126, but only 5/8 pairs favored retention, spanning 0.598–1.634. The reversed trajectory did not favor retention in its within-run medians. The cleaner operator result above did **not** yield a reliable full-step speedup here. No change to the H100 archive and no dev claim.

### Throughput including slow steps

`python -I -B check_timing_tail.py /path/to/replay` also checks summed elapsed time. For complete cycles only, `cycle_seconds` gives eight timed steps per arm per cycle, and `elapsed_steps_per_second` divides each arm's total step count by its total seconds. Unlike reciprocal median duration, a single slow step affects this rate. These are rank-max timed update intervals, excluding data preparation, launch and scoring, not end-to-end throughput.

For the archived two-rank D32/T32 CPU replay (one complete cycle), the mixed reference/indexed times were 3.761/3.887 seconds: indexed achieved 0.967× reference throughput. The same labels running reference only gave 3.425/3.450 seconds (0.993×). The descriptive mixed/control ratio of ratios is 0.975×; a single cycle in each process is not evidence for a general slowdown. A synthetic two-cycle outlier test keeps reciprocal medians equal yet halves elapsed reference throughput, and confirms dropping a partial cycle excludes its outlier. No new GPU measurement or archive change.

### Host-side document boundaries for training

`host_boundaries.host_boundaries(ids, eos_id, device)` takes a CPU NumPy batch, not device IDs. It marks every row start and every position immediately after EOS within that row, returning int32 cumulative lengths on `device` and the integer maximum document length. With host-resident training samples this avoids device `nonzero` and reading a device scalar back; the boundary array still needs to be uploaded. Do not copy device-resident scoring IDs back to use this path.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_host_boundaries.py`: matched against native `doc_boundaries` for singleton, all/no EOS, strided mixed-EOS, and 80 real train batches. Alternating order across 40 batches per shape, 32 calls per timed block: median CPU operator time native/host 65.8/15.1 µs (B1/T2048) and 91.5/22.8 µs (B4/T2048); median paired ratios 4.48× and 4.23×. Six B2/T33 single-rank D32/full-vocabulary MuonH steps from identical initialization produced identical losses and final model-state digests, including an intentionally inserted adjacent EOS pair. Measurements exclude transfers and do not establish whole-step or CUDA gains. Pilot `step_s` excludes boundary preparation, so use an outer wall clock for any future device comparison. Staged GPU archive unchanged.

Prior implementation: `sr-55/inkling-message-mix@b4c241f` already provides the same host algorithm and boundary fixtures. Prefer reusing that module; the incremental evidence here is the equal-step MuonH replay, not a new algorithm.

### How much training time actually runs the switchable CE chunk?

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_chunk_share.py` (seed 5327). Single-rank D32/full V, same train offsets at both lengths. Sum synchronous CPU timings over the last four of six updates. Only the inner chunk function changes between pilot arms. The enclosing explicit CE forward also does both gradient projections and setup. The step additionally includes trunk, backward and MuonH; no data preparation, first-batch parity gate or scoring is timed. Both profiled trajectories matched **all six losses and final model-state bytes by digest** against the original uninstrumented reference trajectory at each T.

| T / arm | Inner seconds | Enclosing CE seconds | Whole-step seconds | Inner share of step (wall / process) |
|---|---:|---:|---:|---:|
| 64 reference | 1.764 | 2.316 | 7.984 | 22.1% / 21.1% |
| 64 indexed | 0.844 | 1.670 | 6.904 | 12.2% / 14.4% |
| 258 reference | 8.758 | 11.175 | 18.715 | 46.8% / 45.2% |
| 258 indexed | 5.096 | 7.592 | 14.546 | 35.0% / 35.5% |

Columns are nested, not additive. T258 has 257 targets, not 258; its tail chunk has one row. A smaller fraction remains switchable after the change. These fractions describe this CPU geometry, not D512/T2048 compiled GPU behavior. Separate sequential trajectories are useful for attribution, not a controlled whole-step timing comparison or separate dev scores. Archive unchanged.

### Will different output slice offsets trigger repeated graph capture?

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_capture_tiles.py`. PyTorch 2.10.0+cu128 on CPU; counting Dynamo backend returns FX `gm.forward`, with `fullgraph=True,dynamic=False`. Three passes of seven 256-row tiles and one 255-row tail (N2047), new tensors and targets each pass; shift the output by one row in the last pass. Synthetic D32/V2048 to isolate the row-count and view guards. Both arms captured exactly **two graphs each**: once at the first full tile and once at the tail. All later calls reused those graphs, even at the shifted destination. Each of 24 scalar losses per arm and 12,576,768 BF16 gradient entries per arm matched eager one-hot. Inputs and all output elements outside each destination slice remained unchanged.

This confirms the frontend can capture the side-effecting functions as single graphs for these CPU inputs. It does **not** establish CUDA guard behavior, successful Inductor lowering, fusion, compilation latency, throughput or reduced BPB. Still require first-batch compiled parity and complete-cycle measurements in the frozen pilot.

### Do AOT functionalized output writes survive complete updates?

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_aot_updates.py`. PyTorch 2.10.0+cu128, CPU only, `torch.compile(backend='aot_eager',fullgraph=True,dynamic=False)` on each inner function, not on the trunk. Seed 5329, single rank, D32/V128256/T258 (256+1 target rows). Three fresh six-step trajectories on the same train tokens: explicit eager one-hot control, AOT one-hot, AOT indexed. First-update parity compared both output tiles with eager one-hot. All six scalar losses and hashes of every named parameter's gradient before every optimizer update agreed across trajectories. Final model digest `667d598d131f88b78c80a59435d06c5b4e5e9fc8dd09f86d74db08ccfeeb9121`, complete optimizer digest `76bb0340fe236dfef75f0cc7f8e7574e09453c2431b6d03a7f32426f95f9c909` for all three. This exercises AOT's handling of the mutated BF16 destination used for head/trunk gradients, beyond simply returning the Dynamo FX graph. It does not generate or test Inductor/H100 kernels and is not a speed measurement or an equivalence claim against the original checkpointed-autograd loss. No archive change.

### Retain the native BF16 head-gradient product until backward

`deferred_dw.DeferredDW.apply` has the explicit pilot CE signature; it is not the checkpointed parent loss. The product `g.T @ h` is already BF16 in both arms. Rather than widen it before saving, save the original tensor and widen a fresh copy on each backward before scaling by the FP32 upstream gradient. Never scale the saved tensor in place. This saves retained bytes without further quantization.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_deferred_dw.py`: D32/V128256, N257. Saved head-gradient storage **16,416,768 → 8,208,384 bytes**; saved hidden gradient unchanged at 16,448 bytes. Every dH/dW entry matched for repeated backward through one loss at scales 1, 0.1273, -1.6543, 0, 1. Two complementary six-update trajectories on real train tokens matched all losses and the final model hash. Four matched non-warmup CPU step time ratios reference/deferred: 0.958, 1.091, 1.054, 1.052 (median 1.053). Too few pairs for a throughput claim. At D512/V128256 the head-gradient storage difference would be 125.25 MiB by shape, **not a measured reduction in peak VRAM**. No change to the staged GPU archive.

### Does deferring dW lower peak process memory at full head width?

`python -I -B check_deferred_peak.py` launches each arm in a fresh single-thread CPU process. D512/V128256, N255 and N256 tested independently, identical synthetic inputs per pair; nonunit upstream gradient. SHA-256 over the scalar loss, full dH and full FP32 dW matched within each pair. Both shapes saved **131,334,144 fewer bytes (125.25 MiB)** in autograd tensors from forward to backward. Linux process high-water RSS in MiB, sampled before hashing, was:

| Target rows | Reference peak through backward | Deferred peak through backward |
|---:|---:|---:|
| 255 | 1257.0 | 1259.3 |
| 256 | 1260.3 | 1258.4 |

Each process had already reached its reported peak by the end of forward. Thus a large, verified saving in retained tensor bytes **did not produce a consistent peak RSS saving** here. Separate processes started between 687 and 692 MiB; one run per arm/shape, opposite launch orders. Single CE tile, no trunk, DDP, optimizer or H100; the production eight-tile peak remains unmeasured. Do not use 125.25 MiB as extra batch-size headroom.

### Deferred dW under CPU distributed gradient reduction

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_deferred_ddp.py` runs two Gloo ranks, `gradient_as_bucket_view=True`, seed 5333. D32/V128256/T258; six global batches with distinct adjacent real train crops on the two ranks. Compare uninterrupted native indexed explicit CE to uninterrupted deferred-dW indexed CE, reinitializing both arms. Each rank's six local losses matched between arms, while the two ranks had different losses as expected. Full reduced parameter-gradient hashes matched on both ranks at every update and between arms. All final model and optimizer digests matched (`1c3f038e…` / `0af3b96a…`). This verifies the fresh FP32 gradient is accepted by the tested distributed bucket reducer. It is not a measurement of NCCL, compiled GPU behavior, memory peak, throughput or dev quality; keep the pilot archive unchanged.

### Full production-shape head: seven tiles plus the tail

Repeat `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_deferred_peak.py 2047 reference` and then `2047 deferred` in a fresh process. D512/V128256, N2047, one synthetic batch for both arms, eager indexed CE. This includes the full BF16 gradient buffer and both head projections, but no trunk, optimizer or DDP. The scalar loss, full dH and FP32 dW had the same combined SHA-256 (`ec22c94f6d9611ffcc04346a02f0ce8125656633b3da88899db641e97fc71ce1`). Saved bytes 264,764,416 → 133,430,272: the same 125.25 MiB difference as the one-tile case.

Process peak before the call / through forward / through backward, MiB: reference **680.5 / 1694.9 / 1694.9**, deferred **689.9 / 1703.2 / 1703.2**. The increase above each process's starting high-water mark was nearly the same (1014.5 vs 1013.3 MiB); the peak was already reached during forward. No evidence of more batch headroom at this CPU shape. One process per arm, not a controlled throughput measurement or GPU VRAM estimate. No archive change.

### Halve inner CE tile size without splitting the loss sum

`subtile_ce.subtile_ce` projects up to 128 rows at a time within each existing 256-row explicit CE call. Store only the per-row loss terms between subtiles and perform the original outer sum once. The gradient buffer and both backward projections stay full size; this targets transient vocabulary-sized tensors during forward, not retained head gradients. Different GEMM row counts need their own device-specific parity check.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_subtile.py`, seed 5334. In fresh CPU processes at N256/D512/V128256 with nonuniform row weights, the combined scalar/full BF16 buffer hashes matched; peak RSS **1006.1 → 820.1 MiB** (isolated inner call, not the full explicit head). Cold single-call times 12.30/12.79 s; no speedup established. At D32/full V/T258, complementary six-update real-token trajectories matched every loss, all pre-update gradient hashes and final model hash. Excluding two warmups, matched whole-step reference/subtile ratios 0.879, 1.227, 0.963, 1.005: median 0.984, no demonstrated throughput gain. Useful as a potential workspace tradeoff only. No measured GPU memory saving or dev result; pilot archive unchanged.

### Does the smaller CE tile lower peak RSS of the full head?

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_deferred_peak.py 2047 subtile`. Same synthetic inputs and normal FP32 saved dW as `2047 reference` at `8f88520f`; only the inner tile changes. Combined scalar/dH/dW digest matched the pinned reference (`ec22c94f…`). At D512/V128256/N2047 the 128-row candidate reached **1727.6 MiB** process peak, versus **1694.9 MiB** for the earlier 256-row reference. The rise above initial high-water was 1036.8 vs 1014.5 MiB. Both peaks were reached by the end of forward and both retained 264,764,416 bytes for backward. Thus the isolated ~186 MiB peak saving did **not** translate to a lower measured full-head peak. Separate single runs, not a causal estimate of a regression or a throughput comparison. Do not change the production pilot based on the inner-only result.

### Which phase sets the full-head memory peak?

`lifetime_ce.LifetimeCE.apply` releases the full BF16 gradient matrix and cast weight after computing dH and the BF16 dW product, *before* widening dW. The original FP32 saved gradient and backward multiply are unchanged. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_lifetime.py reference` and then `release`, each in a fresh process. N2047/D512/V128256, same inputs and upstream as `8f88520f`. Both combined loss/dH/dW hashes matched the pinned reference. Current RSS uses `/proc/self/status`; peak uses `ru_maxrss`.

| Phase | Reference current / peak MiB | Release current / peak MiB |
|---|---:|---:|
| Finished CE tiles | 1334.3 / 1700.8 | 1329.2 / 1694.3 |
| Finished both projections | 1465.2 / 1707.3 | 1461.2 / 1703.4 |
| Immediately before widening | 1465.2 / 1707.3 | 835.2 / 1703.4 |
| After widening | 1590.4 / 1707.3 | 960.4 / 1703.4 |
| After backward | 994.6 / 1707.3 | 990.9 / 1703.4 |

The explicit release dropped current RSS by **626.0 MiB**, consistent with freeing the two BF16 matrices. But the peak was already reached by the time the products finished, with the CE tiles alone within 10 MiB of it. Moving releases ahead of widening cannot remove that earlier peak. One CPU run per arm, no demonstrated peak or speed benefit in production training. No GPU archive change.

### Change the gradient buffer layout rather than its lifetime

`column_ce.ColumnCE.apply` allocates BF16 storage `[V,N]` and writes CE rows through its transpose. The dW projection then takes a contiguous left operand, at the cost of strided writes and a noncontiguous dH operand. Same number of stored elements and same indexed loss reduction as the normal layout.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_column_ce.py`, seed 5335: no differing entries in the loss, full buffer, dH or dW at N257 and N2047 (D32/V2048). Eight D32/full-V/T258 real-token updates with complementary layout assignments matched every scalar loss, pre-update gradient hash and final model hash. After two warmups, paired reference/column step-time ratios 0.804, 1.031, 1.110, 0.880, 0.782, 1.077 (median **0.955**, column faster 3/6). Making the dW operand contiguous did not yield a reproducible whole-step advantage here. Not an H100 result; retain native layout in the staged pilot.

### Slice dW across output vocabulary rows (not across target tokens)

`vocab_dw.vocab_dw(g,h,block=8192)` writes BF16 matrix products into slices of a single FP32 output. Each row still reduces over every target token; unlike splitting the reduction, this does not deliberately change the accumulation order. GEMM implementations may still change with tile geometry. The CE forward and dH are outside this operator.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_vocab_dw.py`. Three reduced CPU tail cases matched elementwise. On synthetic BF16 inputs at full N2047/D512/V128256, fresh-process SHA-256 of the entire FP32 dW matched (`85d11ce5…`). Reference vs vocabulary-sliced: peak RSS **1320.4 vs 1221.2 MiB**, initial high-water 942.7 vs 945.2 MiB, elapsed 18.24 vs 18.00 s. One cold operator call per arm; do not infer a speed gain. The ~99 MiB lower isolated peak is not a complete-head or training peak, and the gradient inputs here are synthetic. No GPU archive change.

### Isolated dW savings versus full-head memory

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_lifetime.py vocab`: replace only the dW projection; no early release, default indexed CE tiles. Same N2047/D512/V128256 synthetic inputs as `8adc353d`. Loss and full dH/dW matched the pinned reference digest `ec22c94f…`. The process reached **1701.8 MiB** by the end of CE tiling; neither projection nor backward raised that peak. The earlier instrumented reference peaked at **1707.3 MiB**, only 5.5 MiB higher (one fresh process per arm, not a reliable peak improvement). Current RSS after both projections was 1606.6 MiB in the candidate. The isolated 99.3 MiB dW saving does not transfer to the complete head because an earlier phase already reaches nearly the same peak. A combined change would have to address both phases and be measured directly; do not add isolated savings. No GPU archive modification.

### Combine both changes rather than adding isolated savings

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_lifetime.py combined`: 128-row inner CE projections plus 8192-row dW slices, no early release. Pinned N2047/D512/V128256 synthetic inputs. The full scalar/dH/dW digest again matched `ec22c94f…`. Report Linux process high-water (`ru_maxrss`) consistently, not current RSS snapshots. Earlier single-arm measurements and the new joint measurement:

| CPU head peak MiB | Standard dW | Vocabulary-sliced dW |
|---|---:|---:|
| Standard CE | 1707.3 | 1701.8 |
| 128-row CE subtiles | 1727.6 | 1614.7 |

Combined peak was 1509.9 MiB through CE tiles and dH; the dW projection raised it to 1614.7 MiB. Nothing later raised it. In this run the combined variant was **92.5 MiB (5.4%) below** the instrumented baseline. This is not the sum of isolated savings: it moves the peak from one phase to another. Four separate fresh processes with matching inputs, not replicated peak estimates; subtile-only used `check_deferred_peak.py`. This is evidence to replicate, not justification for enlarging a GPU batch. No training speed, device memory or BPB result; staged archive unchanged.

### Joint tiling on complete real-token updates (CPU)

`JointCE` combines `subtile_ce` and `vocab_dw` without early release. Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_joint_updates.py`. Seed 5338, D32/V128256/T258: two trajectories switched between joint and standard indexed CE on complementary steps; a third used only standard CE. All three started from the same weights and saw the same ten train crops. Every step's loss and pre-update parameter-gradient digest matched, as did the final model digest (`ec702d316c1475e4f25fd824ef9d33a72d8cbda1ce70806021a6bd42acd84242`).

After two warmups, the median matched reference/joint elapsed-time ratio was 1.021 (range 0.607–1.554), joint faster on 4/8 crops. Timed work includes zeroing, forward, backward and optimizer update; excludes crop/boundary setup and hashing. The all-reference run's two label medians were 2.494 and 2.171 s despite identical kernels. No consistent complete-step speed gain; this test did not measure peak memory, GPU throughput or dev BPB. Keep the staged pilot unchanged.

### Order-balanced peak replication

`python -I -B check_paired_peak.py` runs the same pinned synthetic D512/V128256/N2047 probe four times, in separate single-thread CPU processes. In reference-then-combined order, process peak RSS was 1701.0 versus 1608.8 MiB (92.2 MiB saved); in combined-then-reference order it was 1616.5 versus 1704.0 MiB (87.5 MiB saved). Peak through dH was 1694.4/1695.1 MiB for reference and 1509.7/1510.3 MiB for combined. The combined dW product established the final peak in both cases. Values are `ru_maxrss`, not the current RSS snapshots. All four processes matched the pinned full scalar/dH/dW digest. This replicates the direction and approximate size of the prior 92.5 MiB observation at identical inputs, not a measurement across workloads, complete training, or CUDA allocators.

### Release the BF16 weight copy before sliced dW

`ReleaseJointCE.apply(h,weight,y,subtile_ce,check)` drops both the final CE argument tuple and the BF16 weight reference after computing dH. Unlike the older `release` variant, it does not wait until after dW. `JointCE` retains its prior behavior. A D32/N257/V8201 check with both wrappers, the indexed parity callback and upstream -1.6543 matched loss/dH/dW exactly.

Run `check_lifetime.py combined` then `check_lifetime.py combined_release` in separate one-thread CPU processes using `python -I -B`. At D512/V128256/N2047 both matched the pinned full loss/dH/dW digest. Releasing the cast dropped candidate current RSS from 1360.1 to 1234.9 MiB; dW no longer raised the high-water mark established during CE. Full-head peak RSS was 1604.0 vs 1502.8 MiB (101.2 MiB lower, 6.3%, relative to joint tiling without early release). One fixed-order pair; elapsed head forward + backward was 361.5 vs 381.2 s, not evidence of faster training. No GPU memory, full-model peak or dev measurement. Archive unchanged.

### Released-weight joint head under DDP

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_deferred_ddp.py joint-release` compares `ReleaseJointCE` to **standard indexed explicit CE** (not just `JointCE`). Two loopback Gloo ranks, distinct rank-local train crops, D32/V128256/T258, six optimizer updates from identical initialization per arm, `gradient_as_bucket_view=True`. Every rank-local loss and every post-reduction gradient digest matched between arms. Both ranks and both arms ended with the same model (`1c3f038e54e81881c363d903a4b290caf7342666c72ee4234014b169c2a7450a`) and complete MuonH/Adam state (`0af3b96a8f346d6d7baf735b546c9cea888615b33cdb38d9ec7c52cacd6ffa36`).

After two warmups, median max-rank complete-step time was 6.891 s standard vs 9.006 s candidate. Excludes setup, timing barriers and gradient hashing; includes DDP backward. Candidate ran second and was slower on all four matched timed steps. Equality at these steps is established; fixed order is not a controlled throughput estimate, and Gloo is not NCCL. No new dev score or staged change.

### Short-window position scale

`M.build_doc_meta = with_floor_shortcut(M.build_doc_meta)` (`floor_meta.py`) uses an FP32 ones vector for the stock finite log-scaling configuration when `0 < n_tokens <= n_floor`. The largest one-based document position is at most the flattened token count, so clamping `(pos+1)/n_floor` below at 1 gives exactly 1 and its log vanishes. The branch depends on shape/config, not token values; longer windows delegate to native unchanged. No cross-window cache. This is separate from the packed-bound and single-document shortcuts in sr-54/inkling-docmeta and sr-56/inkling-linear-docmeta.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_floor_meta.py`: all six metadata tensors (values/dtypes/contiguity) matched across 14 packs, including repeated boundaries, N=1, the exact 8192 floor and long contexts with nonconstant scales. D32/full V/T64, six real train-token updates: every loss and pre-update parameter-gradient digest, final model and complete optimizer matched. One-thread eager metadata-only wall time at N2048: one document 150.5 vs 96.0 µs (median paired ratio 1.599); 32 documents 163.5 vs 109.4 µs (1.497). At N16384 the candidate delegates; the 1.058 paired ratio there measures noise/dispatch, not an optimization. No measured full-step throughput, H100 result, or dev BPB change. Staged archive unchanged.

### Skip unit scaling inside full-attention preprojection

`functools.partial(M._full_attn_pre,unit_scale_floor=c['log_scaling_n_floor'])` is an opt-in replacement for `M._FULL_PRE` on a model using the **matching stock position metadata** with finite alpha. The default floor of zero disables it. With N <= floor the Q and relative-state projections already contain the desired BF16 values; bypass FP32 cast, scale multiply and cast back. Longer windows and differentiable scale inputs keep the normal arithmetic. Do not use this specialization with arbitrary supplied scale vectors. No metadata-builder change is required. For compilation, compile the specialized callable, not the default.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_unit_projection.py`: at N2048/D512/floor8192 and N65/D32/floor64 (nonunit tail), all five outputs and VJPs for all three activation inputs and all eleven parameter tensors were equal. Stock-width eager CPU forward+VJP, after two warmups: 1442 vs 1152 ms median, paired native/candidate 1.280, candidate faster 6/8. Unchanged long-window control: paired 1.081, 4/8. Wall time varied substantially; no end-to-end, compiled, or GPU speed claim. Six real-token D32/full-V/T64 optimizer updates matched every loss/gradient and final model+optimizer digests. No staged archive change.

### Unit scaling: adjacent complete steps with an identical-kernel control

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_projection_steps.py` runs two from-scratch models back to back on every crop and alternates which goes first. Seed 5343, full V/D32/T258; the ordinary indexed head and stock metadata are held fixed. Independent native/native replay repeats both initializations and crop order. All four trajectories matched all ten losses, final model and full optimizer state. Timed updates include zero-grad, forward, backward and optimizer; exclude boundaries, digests and setup.

After two warmups, the median paired native/unit wall ratio was 1.056 (5/8 wins), but summed native/unit elapsed time was only 1.015×. Native/native: median 0.994, summed ratio 0.914. Median process-time ratios were 0.987 and 0.990 respectively. The stock-width isolated stage result does not establish a full-step improvement at reduced width; no clear reduction in CPU work. Keep the specialization optional and out of the frozen GPU pilot.

### Block-only Muon scratch on complete steps

`from block_scratch import ScratchMuonH` constructs the ordinary optimizer except for `block_update`; unlike replacing the global `norm_preserving`, this does not change head AdamH. `muon_scratch.py` and `matrix_norm_update.py` come unchanged from sr-53/inkling-adamh-buffer@7b80616d; credit sr-56/inkling-norm-scratch@51a60d00 for the latter. The stock class still invokes the two original functions for blocks.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_block_steps.py`: seed 5345, D32/full V/T64, adjacent updates on identical training crops in alternating order. All ten losses, final model and complete optimizer digests matched both within and across stock/scratch and stock/stock runs. Eight post-warmup steps: stock/scratch 0.460/0.481 steps per wall second (1.045× aggregate, scratch faster 5/8); stock/stock 0.442/0.439 (0.992×). Aggregate process-time ratios were 1.023 vs 1.031 for stock/stock. One reduced CPU replay, not a reliable whole-step acceleration; do not generalize the larger stock-width block-only result to training. GPU archive unchanged.

### Distinguishing clock intervals from actual start-to-start cadence

Run `python -I -B clock_cadence.py <same-run-output-dir>` on matching `ce_timing.json` and `clock.jsonl` files. Zero-based pilot row i corresponds to one-based clock step i+1. The sum of reported per-step max-rank durations is not the sum of rank-0 active time. Nor is either a start-to-start rate. For a complete 16-update cycle, the tool reports the span from first start to last stop (15 internal gaps); it only attributes cadence by arm when the following start is present. The gap after an update contains work from both sides of the boundary, not just that update's kernel. `check_clock_cadence.py` exercises complete, truncated, missing, out-of-order and invalid intervals.

Archived two-rank T32 CPU pilot: mixed arm labels, 7.626789 s rank-0 active, 7.647929 s summed reported, 7.678748 s first-start to last-stop. The 15 internal gaps total 0.051959 s (0.68% of span). Reference-only control: 6.862237 / 6.874884 / 6.888791 s; gaps 0.026554 s (0.39%). Both ended at step 17; neither provides a next start to close the final slot, so neither supports an exact per-arm start-to-start rate. This accounts for already recorded training intervals, not initialization, checkpointing, scoring, GPU performance or BPB. No staged change.

### Closing a real timing cycle with one extra update

`python -I -B check_closed_cycle.py` reads the five pilot sources from `d5ae274`, changes only the CPU-smoke stop from 18 to 19 in a temporary directory, and runs mixed and reference-only two-rank Gloo training (seed 5346, full V/D32/T32). The extra update supplies the following start for step 17; its own duration is not counted. All 19 rank-0 losses and all 337 final checkpoint tensors matched exactly.

One complete 16-update cycle per run. In the mixed run, eight reference slots took 20.685 s start-to-start, eight indexed slots 16.807 s: indexed/reference throughput 1.231×, versus 1.240× from summed reported step times. In the all-reference control the labels took 23.295/23.509 s (0.991× start-to-start, 0.985× reported). One mixed reference step took 4.404 s, substantially longer than its neighbors; do not generalize one cycle to a consistent speedup. These are recorded-clock CPU training rates, not H100, setup-plus-score time or BPB. Frozen GPU archive unchanged.

### Independent two-cycle replication

`python -I -B check_closed_cycle.py --cycles 2 --seed 5347 --control-first` replays 35 updates per run (two warmups, 32 timed slots, one following start). In the mixed run, indexed/reference start-to-start throughput was 1.062× and 1.057× in the two cycles; pooled 1.059× (1.058× from step timers). In the reference-only run the same label ratios were 0.914× and 0.986×; pooled 0.949×. All 35 rank-0 losses and 337 final checkpoint tensors matched. This repeated the direction, not the 1.231× magnitude of the earlier independent single cycle. The control also departed from parity, and T32 uses only one CE chunk. Neither result estimates D512/T2048 compiled GPU throughput or dev BPB. Frozen archive unchanged.

### Crossing the CE chunk boundary with closed timing slots

`python -I -B check_closed_cycle.py --context 258 --seed 5348 --control-first` uses 257 targets (256+1) with the same D32/full-V two-rank Gloo harness. The extra step closes the last interval. In the mixed cycle, eight reference slots took 84.881 s and eight indexed slots 84.900 s: indexed/reference throughput 0.99977× start-to-start (1.00079× from summed step timers). The control ran identical reference kernels for both labels: 63.902 vs 66.300 s, or 0.96384×. All 19 rank-0 losses and 337 final checkpoint tensors matched. This independent closed-cycle run showed no speed gain. It does not invalidate the prior complementary-crop step comparison, which used a different seed and timing design; neither establishes H100 performance. No staged changes.

### Eager indexed CE: recycle the tile logits after scalar loss

`reuse_ce.reuse_ce` has the `indexed_ce.ce_chunk` signature, for use inside the explicit-gradient forward only. After computing the loss, shift/exponentiate the private FP32 logits in place, subtract the indexed target, scale in place, and let `out.copy_` narrow into the BF16 gradient tile. Inputs and weights are not scratch space. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_reuse_ce.py` tests N256+255, D512/V128256, seed 5352, including zero and nonuniform weights. The two scalar losses and both full BF16 buffers jointly hashed to `2d4305e2f5571e5b44f581a8778b7bcdb4e10961a067072529d97c0b68174b19` in all four fresh processes. Baseline/reuse then reuse/baseline peak RSS: 1061.2/871.8 then 876.1/1064.8 MiB (189.3 and 188.7 MiB saved). Total time inside the two tile calls per process: 47.69/44.59 then 52.70/39.91 s, so the faster arm changed with order. Isolated eager CPU measurement only; it does not predict compiled GPU allocations, full training peak, or throughput. Frozen pilot unchanged.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_reuse_steps.py` (seed 5353): complementary alternating kernel labels on four matched T258 train crops, D32/full V, single-rank CPU. Every loss and pre-update gradient digest matched; final model and optimizer state digests also matched. Excluding the first update, baseline/reuse summed durations were 1.251× wall (2/3 reuse wins) and 1.146× process (3/3). Timed zero-grad, forward/backward and optimizer, not gradient hashing or crop setup. Three post-first pairs without an identical-kernel timing control are preliminary, not an H100 throughput estimate.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_aot_updates.py --reuse` runs the existing six-update seed-5329 test with `reuse_ce` under `torch.compile(backend='aot_eager',fullgraph=True,dynamic=False)` against eager one-hot `reference`. On Torch 2.10.0 CPU at T258/full vocabulary/D32, the first update passed both the full-tile and one-row-tail checks. All six losses and pre-update gradient digests, final model (`667d598d…`) and full optimizer (`76bb0340…`) matched. This checks capture and functionalization of writes, not CUDA Inductor fusion, speed, or peak memory. Job 1 uses the original five files from `d5ae274`, without this candidate.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_deferred_ddp.py reuse` extends the comparison to two loopback Gloo ranks, gradient bucket views, and distinct train crops (seed 5333, D32/full V/T258). The two implementations matched each of the six losses on each rank, every post-reduction gradient digest and the final model and optimizer state. After two warmups the median maximum-rank update times were 10.953 s for indexed CE and 8.940 s for logits-buffer reuse; reuse took less time on all four matched updates. The baseline trajectory ran first and the measurement excludes gradient hashing; this is not a controlled elapsed-throughput result or evidence about CUDA.

### Full-head limit of tile workspace reuse

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_lifetime.py {reuse,reference}` (one label per fresh process, reuse first). At N2047/D512/V128256, both arms matched the pinned scalar/dH/dW digest. Baseline → reuse high-water RSS through the tile loop: 1686.14 → 1501.82 MiB (184.32 MiB lower). Through backward: 1696.34 → 1695.93 MiB (0.41 MiB difference). By the dense dW projection the reuse process had reached its overall peak. Elapsed 460.61 vs 405.00 s in one pair, not a controlled speed test. Tile workspace savings are real on this CPU path but do not justify promoting reuse alone to reduce whole-head peak. This is not CUDA allocation telemetry. Submitted pilot unchanged.

### Comparing tile strategies with the dW peak already removed

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_lifetime.py reuse_release`, then repeat with `combined_release` in a fresh process. Both use 8192-row sliced dW and release the BF16 weights after dH. The only difference is full 256-row logits reuse versus 128-row subtiles with their original loss reduction. At N2047/D512/V128256 both full loss/dH/dW digests matched the pinned value. Reuse vs subtiles: peak RSS 1504.63 vs 1504.04 MiB, already reached by the end of the tile loop in both processes. Releasing the weights lowered current RSS by 125.25 MiB in both, but not the high-water mark. One fixed-order pair took 516.0 vs 329.0 s; do not infer a typical speed ratio. There was no incremental peak saving from substituting reuse for subtiles. This CPU comparison does not warrant a separate GPU run; job 1 remains unchanged.

### Reuse *inside* each 128-row subtile

`subtile_reuse.subtile_reuse` keeps a single outer loss reduction and recycles each private FP32 logits tile in place. Run `check_lifetime.py combined_release` and `check_lifetime.py subtile_reuse_release` (separate single-thread CPU processes, in that order, same flags as above). Both slice dW by 8192 vocabulary rows and release BF16 weights after dH. At N2047/D512/V128256 both matched the pinned full loss/dH/dW digest. Baseline → candidate high-water RSS at end of tiles: 1496.31 → 1428.33 MiB. Through backward: 1496.31 → 1466.70 MiB (29.61 MiB lower). For the candidate the peak moved from the tile phase to the weight-gradient product. Elapsed 416.05 → 505.62 s in this single fixed-order pair; no speed claim. A CPU memory option, not evidence of reduced CUDA memory or BPB; the submitted pilot is unchanged.

`joint_ce.ReleaseReuseCE` exposes the full memory variant for explicit-gradient training: select `ReleaseReuseCE.apply` as the outer loss and `ReleaseReuseCE.kernel` as the inner function. It uses 128-row private logits reuse, 8192-row dW slices, and releases the cast weights after dH. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_deferred_ddp.py subtile-reuse-release` verified six D32/full-V/T258 updates on distinct train crops per Gloo rank. Against dense indexed explicit CE, all 12 local losses, post-reduction gradient digests, final model and full optimizer state matched. Excluding two warmups, median maximum-rank time was 7.250 s baseline and 11.901 s candidate; candidate was slower on 3/4 matched updates. Baseline trajectory ran first. Treat as a CPU memory option, not a speedup. No change to job 1.

### Single-document metadata eligibility across the eight pilot ranks

`check_single_doc_coverage.py` replays the seed-0 random train crop offsets from `d5ae274` at T2048 for 4096 steps (adjacent rank windows). It measures eligibility for **sr-56/inkling-linear-docmeta@181f88f6**'s existing shape-only path; not a new metadata algorithm. EOS at the last position of a rank window is not an internal boundary. Native `doc_boundaries` agreed on 512 checked windows. Of 32768 rank windows, 95.26% qualified. Exactly six/seven/eight ranks qualified in 59/1436/2601 steps respectively. All-eight eligibility was 63.50%, versus 67.79% from multiplying the eight marginal rates. The shortcut can run independently on eligible ranks in mixed steps, but rank-averaged coverage is not synchronous step speedup. No timing, utilization or dev measurement; job 1 unchanged.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_rank_tiles.py` counts 64×64 key tiles visited by the frozen Triton forward/dQ loop per query head and layer. The earliest allowed key is monotone across a query tile; use its first query, round down to a key tile, and count through the diagonal. Checked against dense Boolean tile occupancy on tiny, ragged and aligned packs for five window configurations. On the same seed-0 train replay, full/sliding-window-1024 mean rank counts were 520.50/404.25; **every** eight-rank step had a maximum of 528/408. Among the 1495 mixed steps, a multi-document rank tied the maximum on only 85 (for either attention type). Multi-document rank means: 369.88/328.85. Thus multi-document boundaries reduce rank-average attention work without reducing the maximum tile count here; a rank taking the fallback metadata path is usually not the rank with the most attention tiles. This does not identify the slowest rank in wall time: it excludes memory traffic, other operators, communication, and GPU occupancy. No pilot changes.

### Interior tiles: causal validity versus relative-bias eligibility

`check_interior_tiles.py` compares 64×64 tile predicates to dense elementwise masks (including padded ragged rows, document cuts adjacent to tile boundaries, and five window settings). A complete tile needs its last key no later than its first query, its first key at or after the last query's document start, and, for sliding attention, its largest distance below the window. Being entirely beyond the relative bias additionally requires the smallest distance to be at least the relative extent. Among visited tiles on the 4096-step eight-rank pilot crop replay, 15,960,026/17,055,784 (93.58%) full-attention tiles were completely valid, but only 3,798,226 (22.27% of visited) were also entirely beyond relative bias. Sliding: 11,650,931/13,246,343 (87.96%) completely valid and none entirely beyond bias (both window and extent are 1024). This is a branch-eligibility count, not a mask-free GPU implementation, evidence to remove the bias, or a predicted speedup. No staged changes.

### Opt-in forward interior-tile kernel

Set `INTERIOR=True` at `_inkling_attn_fwd_kernel` launch to specialize fully valid tiles. Default is off; backward is unmodified. The per-query-block maximum document start and endpoint inequalities conservatively select complete tiles. Keep the distance mask for the learned relative bias even on valid tiles. `TRITON_INTERPRET=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_interior_forward.py` compared exact FP32 outputs and LSE for frozen `d5ae274`, current default, and opt-in across four synthetic packs, full/sliding attention (8 cases, H2/KV1/HD32). The stock kernel initially failed in interpreter `range` conversion with newer NumPy; the test-only adapter extracts scalar bounds for all three arms. `CUDA_VISIBLE_DEVICES='' python -I -B compile_interior_forward.py` additionally produced SM90 cubins for both flags and both attention modes with stock-width BF16 pointer types; no GPU launch or timing. The larger candidate binaries do not establish speedup. Pilot archive unchanged.

### Forward kernel: alignment changes the offline resource conclusion

Run `CUDA_VISIBLE_DEVICES='' python -I -B compile_interior_forward.py --resources` with and without `--aligned`. The latter flag supplies `tt.divisibility=16` for the eight pointers, six Q/K/relative strides and N, consistent with fresh contiguous T2048/stock-width allocations; it does not claim to capture the running JIT signature. Both cases reassemble the generated PTX with bundled `ptxas -v` for SM90a. Generic full and sliding both used 255 registers/thread and 24 KiB dynamic shared per block. Reported spill store/load bytes (each direction) rose full 84→128 and sliding 52→88 with interior specialization. With alignment annotations all four had **zero** reported spills and 42 KiB dynamic shared; full used 220→218 registers/thread, sliding 204→214. Static shared 0 for all. The coarse resource ceiling remained two 4-warp blocks per SM for every variant. These are static assembler metrics, not runtime spill traffic, achieved occupancy, latency or a reason to enable the branch. Check the actual JIT specialization when profiling on H100.

### BF16 interpreter false parity: require an independent arithmetic check

`TRITON_INTERPRET=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_interior_forward.py --bf16` **fails** on the first packed N259, H6/KV2/HD64/R1024 full-attention case. Frozen, default and opt-in kernels agree with one another, but maximum absolute differences from an independent PyTorch tile-order oracle are 801112064 (output) and 12132445184 (LSE). The guard stops there; the remaining BF16 cases were not validated. `check_interpreter_dot.py` with the same environment isolates the problem: `tl.dot(I16,I16)` on BF16 inputs with FP32 output has diagonal 264257536 instead of 1 (exactly 16256²; 16256 is the BF16 bit pattern for 1). FP32 and FP16 identities were exact. The eight prior FP32 attention comparisons also still pass. Do not use this installed interpreter to certify native BF16 correctness; this does not implicate hardware tensor cores or prove a CUDA failure. No pilot change.

`check_interior_forward.py --fp16` (same interpreter environment): four stock-width H6/KV2/HD64/R1024 cases, packed N259 and single-document N1089, both full and W1024. Frozen, current default and opt-in outputs/LSE matched bitwise on every case. Max absolute error against the independent FP16 tile-order oracle was 0.00048828125 output and 4.77e-7 LSE on the packed cases, 0.000244140625 and 9.54e-7 on both long cases. These satisfy the predeclared 0.002 / 2e-5 limits. The long cases cross the 1024-token bias and window boundaries. This positive control uses FP16, not the production BF16 dtype, and does not repair the interpreter's BF16 arithmetic or establish GPU throughput.

### Native BF16 smoke gate for a future timed run (not yet run on H100)

`interior_gpu_gate.gate()` is an optional forward-only preflight, to be called by **all eight** ranks after selecting their CUDA devices and initializing NCCL. It uses deterministic synthetic N2048 inputs at stock dimensions; odd ranks have a ragged boundary, even ranks one document. Both full and sliding native default vs `INTERIOR=True` must have exactly equal outputs/LSE, and must agree with the independent CPU BF16 oracle within max absolute errors 0.016/2e-5 across ranks before timing that mode. Two default labels and one opt-in run in all six orders, same output storage, 16 launches per event interval. Reports maximum-rank event ms per launch and paired median/summed ratios. Not end-to-end throughput. No training data, weights or caches shipped. `check_gpu_gate.py` passed CPU input/oracle, timing summary/error handling and no-NCCL guard tests only. No GPU gate was run, and it is not part of the queued pilot.

`check_oracle_cost.py` compares the timed preflight's CPU oracle with its `6f0d4c55` implementation. Gather BF16 relative bias before converting to FP32 (only the current 64 keys), and convert q once. Full N2048 synthetic single/packed inputs, full/W1024, opposite first arms within each window: all four complete BF16 outputs and FP32 LSE tensors finite and exact. One single-thread CPU run, baseline/candidate process seconds by pair: 1.359/0.808, 1.164/0.722, 1.269/0.734, 1.281/0.747. Ratio of summed times 1.684; applies only to this CPU diagnostic, not GPU training, scoring or simultaneous eight-rank wall time.

### Halving the forward query tile (key tile stays at 64)

`check_interior_forward.py --fp16 --query32` (CPU interpreter) and `compile_interior_forward.py --resources --aligned --query32` (offline BF16 SM90a). With default masks, all four FP16 full/sliding, packed N259/single N1089 outputs and LSE match the frozen 64-row kernel exactly; max discrepancies vs independent oracle 0.0004883 and 9.54e-7. At plausible production alignment, shrinking BLOCK_M from 64 to 32 changed registers/thread 220→157 (full) and 204→157 (sliding), dynamic shared 42→28 KiB, zero reported spill loads/stores for all four. Coarse resident four-warp block ceiling 2→3. Smaller query tiles double grid size at N2048 (192→384 blocks, H6), potentially increasing repeated K/V reads. This is a candidate for native BF16 parity and event timing, not evidence of achieved occupancy or a speedup. No production launch defaults changed.

`check_query_tiles.py` replays 4096 seed-0 eight-rank training crops at T2048, comparing query32/key64 to query64/key64. Dense Boolean-mask occupancy checks cover ragged document/query/key edges. Per-head mean logical K/V rows loaded (for each of K and V) rose 33,312→65,577 full and 25,872→50,702 sliding. Dot cells per rank fell only 0.035% in both cases. At the maximum-work rank per step, dot cells were unchanged and key tile visits doubled (528→1056 full, 408→816 sliding). Logical row counts account for the partial last key load on half the query32 blocks; they do not account for cache reuse and are not HBM bytes or runtime. Keep query64 as the default pending native timings.

`compile_interior_forward.py --launch-sweep --aligned --resources`: fixed default 64×64 geometry, BF16 SM90a, plausible alignment, full and W1024. All twelve 4/8-warps × 1/2/3-stages × full/sliding configurations compile without reported spills. For stages 1/2/3, four-warps registers per thread: full 216/220/215, sliding 219/204/212; dynamic shared 24/42/58 KiB. Eight-warps: full 164/167/161, sliding 169/172/166; shared 32/56/72 KiB. Eight warps lowers register count *per thread*, but permits only one block/SM versus two for four warps: all twelve have the same coarse eight-resident-warp ceiling. No launch setting improves this ceiling without changing geometry. Not measured occupancy, correctness, or timing; retain four warps/two stages pending hardware evidence.

`compile_backward_warps.py`: aligned BF16 offline SM90a, 64x64, two stages, H6/KV2/HD64, R1024. dQ/dRel compiles spill-free for both full/sliding with 4 or 8 warps (warp ceiling stays eight). dK/dV is different: 4→8 warps reduces assembler spill store/load bytes full 172/160→44/24, sliding 104/92→0/0. Shared memory rises 121.5→125.5 KiB, one block/SM ceiling for both, four→eight resident warps ceiling. At T2048 the dK/dV grid has only 32×2=64 blocks per rank, unchanged by the warp count. Prioritize dK/dV alone for native gradient parity and event timing, not a blanket change to all kernels. Static assembler figures, not a captured JIT launch, measured spill traffic or speedup. Frozen pilot unchanged.

`dkv_gpu_gate.gate()` is an optional isolated dK/dV test for a later eight-rank NCCL smoke, not called by the submitted pilot. Each rank uses stock BF16 T2048 geometry and a shared four-warp forward result per window type. Require all finite, exactly matching dK and dV across the 4/8-warp backward launches on every rank before timing. Six permutations of 4/4/8-warp labels, 16 launches per interval, cellwise maximum across ranks; no forward time in these intervals. `TRITON_INTERPRET=1 python -I -B check_dkv_gate.py` tested FP16 packed N131 with independent dense FP32 autograd, H6/KV2/HD64. Full attention max abs dK/dV errors 0.001490/0.001915; W65 errors 0.001490/0.002668, below the preregistered 0.006. Complete interpreter arms matched; the interpreter does not reproduce native warp scheduling. No H100 timing, native gradient parity, or model update tested.
