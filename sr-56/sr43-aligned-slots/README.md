# Direct input-slot assembly with the sr-43 continuation convention

Claim #8c87a56. Builds on `sr-43/exp04@3e6d20e3` (auto/161) and `sr-56/sr26-slot-assembly@11fa3964`. Do not install the sr-26 helper unchanged. Here `bos_align` prepends BOS only for a suppressed continuation of length at least two not already starting with BOS. The segment still occupies the same number of positions: omit its last source token; move its eligible category suffix one position later. No orphan-prefix relabeling. Initialize suppressed positions, synthetic segments and the entire tail even when a slot is reused. IDs go directly into the acquired slot, categories/eligibility into existing scratch. Targets, document metadata, queue events, model, ensemble and scoring unchanged. For integration copy `slot_assembly.py` next to `train.py` and apply `trainer.patch`.

CPU differential: two seeds × 512 poisoned destination cases with alignment on/off, including EOS padding around 2048 boundaries, real/synthetic segments, full and partial suppression. All three arrays matched the parent. With alignment on, all eight delivered fields matched across 192 paired batches (48 per seed/shape); four 8-update tiny causal predictors had exactly matching losses and updated parameters. Synthetic uint16 source/9-category tags, one simulated rank slice, one Torch thread. Not train corpus, H100s, or full ensemble updates.

| Seed | Global B/T | Isolated assembly ratio | Threaded delivery ratio | Delivery wins / 6 |
|---|---|---:|---:|---:|
| 56 | 16/16384 | 1.261× | 1.032× | 5 |
| 56 | 8/32768 | 1.389× | 1.038× | 4 |
| 57 | 16/16384 | 1.245× | 1.218× | 4 |
| 57 | 8/32768 | 1.542× | 1.012× | 5 |

Median paired parent/candidate wall per cell. Assembly: 8 alternating pairs of 160 rows; parent includes copying to destinations. Threaded: depth-four ring, unpaced CPU clone consumer; six alternating pairs of 96 batches after eight warmup batches per arm. A faster unpaced feeder need not change the number of training steps. Keep the parent in production pending measured member/stage wait and a device step-wall improvement; see `sr-56/sr43-member-waits@d2b0581f`. No new GPU result or alteration to frozen fasttag archive.

Reproduce: export the pinned parent trainer and model into a fresh directory; copy the trainer to another empty directory and run `git -C "$second" apply /path/to/trainer.patch`. From outside both exports: `OMP_NUM_THREADS=1 python -IB /path/to/check.py /first/train.py /second/train.py /first/model.py`. Checks source hashes, verifies the actual patched producer invokes the helper, and extracts only required definitions. Raw timings and matched CE values in `results.json`.
