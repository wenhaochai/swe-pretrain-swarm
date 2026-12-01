# Full Inkling logits without FP32 staging (Group D: `f4dc703`)

Copy `score_head.py` beside the owner Inkling `model.py` (SHA256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`). Import `from score_head import score_head`. In `_M.logits` keep everything through `h = self.model.hidden(...)`, then use `return score_head(h, self.model.lm_head.weight).view(B, T, -1)`. This is evaluation-only. The reference widens values **after** a BF16 matmul; this change removes that widening, not any arithmetic precision in the projection. Assumes a BF16 hidden tensor, same device as weights. Returns every row and every vocab entry; no adaptation, no cross-call state. Not equivalent to downcasting a head originally computed in FP32.

`nanotb.bpb._bits_of` explicitly accepts any floating dtype and widens each selected chunk to FP32 before normalization. The returned buffer takes 2 rather than 4 bytes per logit: at B1/T32768/V128256, 7.83 vs 15.66 GiB. This is a tensor size, **not measured peak memory**.

Reproduce (single CPU thread, PyTorch 2.10):

```sh
for k in 0 1; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check.py /opt/start/arch/inkling_2_mini "$k"; done
```

Two independent processes. Both the single-chunk and uneven multi-chunk logits were exactly equal after widening. Five reduced Inkling SGD steps interleaved with inference gave identical losses and final tensor bytes (SHA256 `839decde10e5333aa6c412ae73bb75589c7fc7a20d0e925a3fb761fc131d4f01`). Prefix perturbation and repeat calls were exact. The full `bpb.token_bits` check used 173 synthetic IDs and overlapping T64 windows: identical per-token bits including the unscored first token. No dev reads.

| N/V/D | Head ms, ref → compact (process 1; process 2) | Head + select half + judge FP32 bits ms |
|---|---|---|
| 256/32768/128 | 96.14 → 81.61; 97.22 → 82.28 | 121.28 → 107.37; 121.26 → 107.27 |
| 4099/2048/64 | 59.87 → 49.12; 58.28 → 47.50 | 82.76 → 73.29; 79.90 → 70.16 |

Reduced whole-session scoring including trunk: 438.2 → 437.4 ms and 416.1 → 404.4 ms. The isolated gains are reproducible here; there is little whole-session gain at this small vocabulary. No H100 timing, full-dev run, or new BPB claim. Test as a scoring-only change paired with an existing Inkling run; do not compare unmatched training checkpoints to attribute BPB.

## Full source vocabulary with a trained checkpoint

Use the **mixed** two-rank `--cpu-smoke` checkpoint produced by `sr-53/inkling-ce-pilot@d5ae274` (seed 0, 18 MuonH updates). The checkpoint is local-only and must not be packaged. Run four fresh processes:

```sh
for arm in reference compact compact reference; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_checkpoint.py /opt/start/arch/inkling_2_mini "$CHECKPOINT_DIR" "$arm"; done
```

V128256, reduced D32, T128 test cap; three 275-token excerpts taken within three `/data/train` sessions, four overlapping windows each. For each process, warm one window, then time three complete `bpb.token_bits` passes over the same three excerpts. Every pass gave the same byte digest of all 822 scored token bits (`446109d13d56b742b15c03fc2ed32fa6127bd77039103118cf29a8686f6bde2b`); each excerpt's first bit was NaN as expected. This measures the trunk, projection and judge normalization on pretokenized input, not distributed dev scoring or tokenization.

| Fresh process, in run order | Median scoring seconds | Whole-process peak RSS (MiB) |
|---|---:|---:|
| Reference | 2.945 | 857.1 |
| Compact | 2.281 | 841.8 |
| Compact | 2.341 | 857.2 |
| Reference | 2.709 | 856.7 |

**Complete CPU scoring was 1.29× and 1.16× faster** in the forward/reversed pairs. Peak RSS did **not** consistently decrease; it includes imports, checkpoint loading, allocator retention, gathers and FP32 normalization. Do not equate half the returned tensor size with half the process memory, or extrapolate CPU scoring time to an H100.

## Cast the immutable scoring head once (separate ablation)

Use `from prepare_head import prepare_score_head; scorer = prepare_score_head(scorer)` **only after loading the native checkpoint into a dedicated static eval instance**. The pinned wrapper casts the complete head to BF16 on *every* call. Cast it once, leaving the wrapper, projection chunks, FP32 output, and judge normalization unchanged. No window data are consumed to prepare the head. Do not save this copy in place of the training checkpoint, attach it to an optimizer, or use it when adapting the head. Tested independently of the compact-output module.

For each checkpoint run `check_prepared.py /opt/start/arch/inkling_2_mini "$CHECKPOINT_DIR" "$arm"` using the CPU command above, fresh processes in `reference prepared prepared reference` order. D32 is the 18-step trained fixture above; D512 is the native freshly initialized full-width fixture from `sr-53/inkling-meta-load@5eaebfa` (`check.py ... fixture OUT`). Both V128256. All complete FP32 logits for three input lengths (64,63,62) and all 142 predicted token bits from a real train excerpt (4 overlapping T64 windows) had identical hashes across arms. Four repeated scoring passes per process. No dev reads.

| Width | Pair | One-time cast | Load through 3 calls (s), ref → prepared | Median 4-window scoring (s), ref → prepared |
|---|---|---:|---:|---:|
| D32 | forward | 0.0025 s | 0.911 → 0.863 | 0.525 → 0.508 |
| D32 | reversed | 0.0030 s | 0.861 → 1.234 | 0.509 → 0.509 |
| D512 | forward | 0.0421 s | 3.592 → 3.429 | 2.706 → 2.512 |
| D512 | reversed | 0.0433 s | 3.581 → 3.473 | 2.717 → 2.535 |

At full width this saved 6.7–7.1% of subsequent CPU scoring time; even the three-call startup comparison favored preparation. At small width the effect was inconsistent. The short windows emphasize head conversion relative to long-context attention. No compiled H100, full-32K or official dev measurement, and no claim that preparing the head and returning compact logits have additive benefits.
## Prepared × compact, full width at T256

Run `check_cross.py /opt/start/arch/inkling_2_mini "$CHECKPOINT_DIR" "$arm"` with the single-thread CPU flags above and the D512 initialized fixture. Fresh processes in `reference prepared compact both both compact prepared reference` order. One pretokenized train excerpt, four overlapping T256 windows. Startup includes checkpoint load, any conversion, and the entire first `bpb.token_bits` pass. Steady = median of two subsequent passes. Numbers below are seconds in forward/reverse order, not independent data samples.

| Arm | Load through first score | Steady scoring |
|---|---:|---:|
| Reference | 10.544 / 10.678 | 8.993 / 9.085 |
| Prepared weight | 10.625 / 10.453 | 9.139 / 8.870 |
| Compact output | 10.881 / 10.475 | 9.092 / 8.942 |
| Both | 10.494 / 10.593 | 8.916 / 8.757 |

All 526 predicted token-bit values matched in all 24 passes (SHA256 `823528ddb6340683b03f4533fe068aa1ef783807e31b1e2c6160b7cd0c2bdd8c`). Relative to reference, both changes together cut steady scoring time by 0.9% and 3.6%; neither change alone consistently helped. Startup-inclusive savings were under 1% in both pairs. Do not sum the earlier short-window savings or promote to a separate GPU job on these timings. This check measures CPU scoring, not training, 32K windows, or official dev BPB.

## Static `inference_mode` instead of `no_grad`

`static_logits.py::static_logits` wraps only the pinned dedicated static evaluation instance's `logits` call; it does not modify the judge, weights, output dtype, or head algorithm. Not for TTA, training, or consumers requiring ordinary (non-inference) tensors. Use a new scorer instance for those uses. `check_static_logits.py /opt/start/arch/inkling_2_mini "$CHECKPOINT_DIR" "$arm"` with the CPU flags above, fresh processes in `reference inference inference reference` order. D32 trained and D512 initialized fixtures as above, V128256. Same real train excerpt, T64, four overlapping windows. Each process checks future-token perturbation and repeat logits, then times four full `token_bits` passes. Per width, the full first-window FP32 logits digest and digest of all 142 scored token bits matched across processes; only the candidate returned inference tensors.

| Width | Forward pair, reference → inference (s) | Reverse pair, reference → inference (s) |
|---|---:|---:|
| D32 | 2.138 → 2.551 | 2.337 → 1.696 |
| D512 | 9.748 → 9.946 | 9.995 → 9.806 |

No consistent scoring speedup at either width: both changed sign with process order. Keep native `no_grad`; no CPU timing basis to spend a separate GPU slot or combine this with earlier head optimizations. No H100, full-window, or official dev measurement.

## Interleaved replay with judge stateless probe (train only)

Run `check_stateless.py /opt/start/arch/inkling_2_mini "$CHECKPOINT_DIR"` with the single-thread CPU flags above and the D32 trained pilot fixture. Each arm loads the same checkpoint afresh. Three different train sessions supply excerpts of 73, 109 and 151 tokens. Call the real `bpb.stateless_probe_init` and `stateless_probe_check` on the first excerpt, with 64 sampled positions and all vocabulary columns. In between, compute full logits on A and B, score C/B/A with `token_bits` at cap 96, and replay B and A. Compare all logit values after widening, all 330 predicted token-bit values, and the before/after digest of every model state-dict tensor (after any setup, within each arm).

Native, compact, and prepared+compact each returned `ok=true, skipped=false, max_diff=0.0` for the probe. Full logits and token bits had identical digests across arms and the model state did not change in any arm. This is a trained CPU fixture using the judge helpers, **not** the official speedrun judge, a dev score, or a 32K-window guarantee. No timing claim, adaptation, cached window data, or modification to the staged GPU run.

## Direct widening write, still returning FP32

`fp32_head.py::fp32_head(h, weight, chunk=4096)` computes the same BF16 projection as the pinned Inkling head, but writes it into the existing FP32 output slice with `copy_` instead of materializing a separate FP32 tile and copying from that tile. Output still uses four bytes per logit. This is an alternative to compact output for consumers that require FP32. No scoring data or prepared weights are saved across calls.

For both checks use the CPU flags above and four fresh processes (`reference direct direct reference`). Run `check_fp32_head.py ARM`: synthetic N257/D32/V128256, forced chunk size 128 (including a one-row tail), five distinct projections. All FP32 outputs matched byte-for-byte. Median post-warmup head seconds in run order **0.274/0.233/0.157/0.205**; whole-process peak MiB **668/631/629/697**. Run `check_checkpoint.py /opt/start/arch/inkling_2_mini "$CHECKPOINT_DIR" ARM` on the trained D32 pilot checkpoint. The normal chunk limit applies here. The three real train excerpts (12 overlapping T128 windows) gave the same 822 token-bit values in every pass. Complete pretokenized scoring seconds **3.886/2.889/15.302/16.607**, peak process MiB **854/856/851/846**. Both pairs favored direct writing in time, but the large drift rules out projecting a reliable speedup; the head-only peak improvement did not translate to a lower process peak in complete scoring. No H100, production width/32K, or official dev measurement.

### Within-process FP32 direct-write timing control

`check_direct_pair.py /opt/start/arch/inkling_2_mini "$CHECKPOINT_DIR"` uses the same trained D32 model in both wrappers, four distinct real train excerpts and four overlapping T128 windows per excerpt. Each excerpt is scored with native/direct and native/native (A/A); vary both which comparison runs first and the order of the labels within each pair. Warm both wrappers first. All 1,096 predicted token-bit values matched across calls.

Median matched native/direct time ratio **1.038**, direct faster on 3/4 excerpts. Per-excerpt native/direct seconds: 2.811/2.525, 1.611/1.499, 1.427/1.492, 1.406/1.404. Identical-wrapper A/A median label ratio **0.897**, second label faster on 1/4. The null comparison departed from one by more than the observed improvement. Do not treat the direct-write operator's memory advantage as a dependable whole-scoring speedup. No official dev or GPU result.

### What fraction of ranked time can a scoring-only change affect?

`python -I -B score_wall_share.py /path/to/forum 2c60ac7449536ed8ee46b7a7b4139a01297e65d5` reads collector JSON only. At that revision 118 qualifying speedrun records have positive finite times, passed causal/roundtrip checks, and no error or over-budget flag. Their median score/total fraction was **7.75%**. The winners reconstructed from those records match the README. Holding training and all other time fixed:

| Winner / record | Train s | Score s | Total s | Score share (upper bound on total-time reduction) | Seconds saved if scoring took 20% less time |
|---|---:|---:|---:|---:|---:|
| ≤900 / 109 | 795.1 | 81.0 | 876.1 | 9.24% | 16.2 |
| ≤1800 / 73 | 1309.1 | 143.5 | 1452.5 | 9.88% | 28.7 |
| ≤3600 / 152 | 3399.5 | 92.6 | 3492.1 | 2.65% | 18.5 |
| ≤7200 / 157 | 6596.1 | 136.4 | 6732.6 | 2.03% | 27.3 |
| >7200 / 158 | 8484.7 | 157.9 | 8642.7 | 1.83% | 31.6 |

These are observed stage times for **other recipes**, not Inkling profiles. A 20% reduction of the entire scoring stage is illustrative, not a measured benefit of any head optimization. Even that would reduce the best overall run's wall time by only 0.41%, and would not change its fixed-checkpoint BPB. Keep the next GPU measurement focused on training steps; measure the pilot's own stage times before transferring these fractions.

### Write compact BF16 tiles directly into their destination

`out_head.out_head(h, weight, chunk=4096)` replaces only `score_head`'s multi-tile projection. `torch.mm(..., out=out[sl])` writes each BF16 result into its own fresh contiguous destination rows; a single tile uses the original matmul. Inference only; no persistent output buffer. Baseline for these ratios is **compact BF16**, not the original FP32 scoring head.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_out_head.py <pilot-model-dir> <from-scratch-D32-checkpoint>` (seed 5349). Exact full logits on two uneven shapes. After two warmups, eight adjacent alternating pairs: N4099/V2048/D64/tile4096 median baseline/direct wall 1.200× (4/8 wins), process 1.268× (8/8); N257/V128256/D32/tile128 wall 1.268× (7/8), process 1.222× (7/8). Eight train-only session excerpts on the same diagnostic checkpoint returned identical per-token bits across 1,168 predictions. With T64 windows and a **forced tile of 32** to exercise multi-tile scoring, six timed pairs had wall ratio 1.178× and process ratio 1.038× (5/6 wins on both). Small CPU test, no identical-kernel timing control, not default-size CUDA windows or official dev scoring; no GPU archive change.

### Direct BF16 output: independent identical-kernel timing control

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_out_control.py <pilot-model-dir> <from-scratch-D32-checkpoint>`. Seed 5350; same T64/tile32 geometry, new train excerpts. Labels A and B use compact BF16 copy, C writes directly. After one warmup excerpt, all six label orders were used once, scoring each excerpt with all three labels. Across seven excerpts (1,022 predictions), all token bits matched exactly. Median baseline/direct **wall** ratios were 0.987 (A/C) and 0.962 (B/C), with aggregate ratios 1.009 and 1.002; baseline A/B aggregate 1.007. Median **process-time** ratios were 1.025 and 1.024; aggregate ratios 1.022 and 1.021 (A/B aggregate 1.001). The earlier wall improvement did not replicate, although the small process-work reduction did. These two controls share the same direct timings, not two independent runs. No evidence to promote this for default GPU scoring.

### Does writing into the final rows reduce peak memory?

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -I -B check_out_peak.py` measures Linux process high-water RSS immediately after the head returns (before streaming the output hash). Fresh processes, copy/direct/direct/copy order, identical seed 5351, synthetic N1025/V128256/D32, tile 512. All four contiguous BF16 outputs had SHA-256 `9bc2f19d5c9bb05c2f819e45e374065f333ed75752f1468bc920916844713dbf`. Pre-head high-water marks were 439.9/453.5/452.9/450.2 MiB; post-head peaks were 955.0/965.3/965.8/964.1 MiB. Direct write did **not** lower absolute process peak in either pair. Avoiding an explicit 125.25 MiB result tile in Python does not establish equivalent process memory savings. This test does not attribute allocations inside GEMM or measure full-model/GPU scoring memory.
