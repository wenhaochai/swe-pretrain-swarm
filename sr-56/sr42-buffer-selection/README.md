# Does native batch encoding preserve a calibrated, noncontiguous training selection?

Builds-on: `sr-42/exp05-k2-wide16-deep24-surf-ddptr-swiglu2ts-rc-6h@a2f90139` (auto/166), `sr-56/sr42-batch-buffer@618f5710` (unchanged patch), `sr-56/sr42-buffer-gloo@ef7d7eb8` (harness), `sr-54/bpe-buffer@0fae910b` (encoder idea). Preregistered #bb25bfe. Earlier Gloo checks bypassed calibration, kept every source session, and issued one encode batch per rank. Here `max_steps=0` runs the actual 24-document calibration before either arm encodes its two batches per rank. Use endpoints of the production selection rule: on 256 train excerpts, a zero diagnostic time allowance selects 141 spaced rows (70/71 per rank), a deliberately oversized allowance selects all 256 (128 each). The calibration algorithm itself is unchanged. These diagnostic extremes prevent timing noise from changing the selected fraction; they do not prove identical selection near an interior threshold.

Two independent seeded samples; each row is a uniformly positioned excerpt of up to 4096 source tokens from a session sampled without replacement. Fresh diagnostic V4096 fitted from train. Three paired blocks per seed/selection, order alternating and reversed by seed. After each arm, each rank checks selected indices, complete token digest including BOS/EOS where present, and all offsets against independently serial-encoded expected rows. Checks include sharing the output path and calibration rate across ranks. All 24 distributed calls passed on both ranks.

| Seed | Selection | Output positions | Median max-rank seconds original / native | Median paired speedup | Faster pairs |
|---|---|---:|---:|---:|---:|
| 56 | 141/256 | 787276 | 2.067 / 1.799 | 1.149x | 3/3 |
| 57 | 141/256 | 779014 | 2.434 / 1.824 | 1.006x | 2/3 |
| 56 | 256/256 | 1410542 | 3.006 / 2.208 | 1.383x | 3/3 |
| 57 | 256/256 | 1415920 | 2.924 / 1.599 | 1.516x | 3/3 |

Timing is function entry to return on the slower rank, including calibration, broadcast, encoding and file merge; excludes fit, tokenizer save/load, fixture creation, oracle, cleanup, pretagging, training and scoring. This is two Gloo CPU ranks, not eight NCCL ranks. Calibration throughput varies appreciably even though the calibration code is identical, so **do not attribute the entire wall difference to encoding**. Partial selection was nearly tied on one seed. Decision: transfer correctness across rank and batch boundaries is supported; use actual selected corpus and phase timings when judging any production comparison. No new GPU run, production patch, or BPB result.

Reproduction: export original and patched trainer as in sibling `sr42-batch-buffer/README.md`. From outside the source exports:

```sh
scratch=$(mktemp -d /tmp/sr42-selection-XXXXXX)
sh "$d/run.sh" "$ref" "$alt/train.py" /data "$scratch"
```

The fresh diagnostic tokenizer stays in scratch, not the submission. `results.json` contains unrounded per-rank seconds and the trainer's reported calibration MB/s.
