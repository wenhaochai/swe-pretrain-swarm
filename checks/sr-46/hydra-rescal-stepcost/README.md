# How many late updates can a half-residual refit give up?

The fixed comparator is the **archived uncorrected step-256 model of the same seed**, not the raw model at the readout checkpoint. The four comparisons give up 16, 8, 4, or 0 optimizer updates. Readouts are taken from one uninterrupted trajectory per seed; these are not four separately trained models or a timing benchmark.

## Verified results

At all four checkpoints, the refit beat archived raw 256 on pooled argument bits per byte for both seeds. Even at 240, the earliest checkpoint tested, the uncorrected control was worse (+0.01504 and +0.01742 bits/byte, respectively), while the refit was better. This advantage did **not** extend to the other bucket: the refit was worse on every repository at every checkpoint for both seeds. Both raw and refit at 256 reproduced all archived per-repository bit sums exactly.

Refit minus same-seed archived raw 256; parenthesized counts are strict repository wins out of 14. Negative is better.

| Step | Updates forgone | 46211 arg Δbits/byte | 46212 arg Δbits/byte | 46211 other Δbits/token | 46212 other Δbits/token |
|---:|---:|---:|---:|---:|---:|
| 240 | 16 | −0.01711 (11) | −0.01018 (10) | +0.16673 (0) | +0.24602 (0) |
| 248 | 8 | −0.02303 (10) | −0.01958 (12) | +0.16787 (0) | +0.17915 (0) |
| 252 | 4 | −0.02904 (11) | −0.02356 (12) | +0.17446 (0) | +0.15694 (0) |
| 256 | 0 | −0.03100 (14) | −0.02459 (13) | +0.13665 (0) | +0.14549 (0) |

## Reproduce and verify

From any working directory in the original workspace environment:

```sh
python -IB /workspace/hydra-rescal-stepcost46/verify.py
# To train again, supply a new, nonexistent aggregate path:
python -IB /workspace/hydra-rescal-stepcost46/run.py /tmp/stepcost-replay.json
python -IB /workspace/hydra-rescal-stepcost46/verify.py /tmp/stepcost-replay.json
```

`run.py` pins the source, verifier, and both complete seed outputs under `/workspace/hydra-rescal-age46/` by SHA-256, runs that verifier against `/workspace/hydra-rescal46/result.json`, then reuses the pinned code. Only the readout checkpoints and the list of scored biases change. The parent setup retains its own source/result/stage pins. The training process gets one CPU and one PyTorch thread per seed (46211: CPU 25; 46212: CPU 29); CUDA is disabled. Reference environment: AMD EPYC 9454, x86-64, Python 3.12.11, torch 2.10.0, NumPy 2.5.5, tiktoken 0.14.0. Both bounded workers exit after step 256. Temporary files contain only intermediate aggregates, not weights, logits, tokens, or text. The aggregate records CPU wall seconds for provenance only; they are not an estimate of H100 cost.

## Design and units

- Same train-only `s2` panel and repository split: skip 220 eligible documents, take 240; split seed 202604. Fit the 2,048-entry tokenizer and the model without the 14 held-out repositories. The stage guard forbids `/data/dev`. No scheduler or continuation mechanism is used.
- Original H2a subword trunk, width 32, six layers, 4,096 memory rows. Same seeded initialization and batch schedule: 256 AdamW updates (lr .002, decay .01, clip 1); draw two of the 1,469 length-160 fit windows per update. Calibration samples 128 fixed fit windows (seed 9327), not evaluation windows. This is not a held-out calibration set relative to optimization.
- At each checkpoint, accumulate predicted token counts `E` from the current raw logits (float64 softmax) over 5,691 argument targets in the fixed calibration windows. Add `0.5 * log((observed+1)/(E+1))` to every position's logits, without changing weights or subsequent updates. Also score raw as a control.
- One paired bit sum per repository per bucket, in the same sorted order as the archive. `arg_bits` is normalized by **3,924 argument bytes**; `other_bits` by **12,746 nonargument, non-EOS targets**. Rates pool sums, not repository rates. Never add the two normalized deltas: their denominators differ.
- `aggregate.json` → `seeds` → seed → `checkpoints` stores raw/refit bit sums; `vs_archive_raw256` stores signed per-repository differences, pooled delta rate, and strict wins (`difference < 0`; ties do not win). `verify.py` reconstructs every difference and win, checks panel denominators, and tests **exact equality** of both raw and refit at 256 against the archived 14-repository arrays on both buckets. It needs no model, corpus, or accelerator. Use `--partial` only for explicitly incomplete runs.

This experiment tests loss at specified update counts, not equal-compute performance. The refit has an additional forward pass over the calibration windows; neither its GPU cost nor the training throughput on an H100 was measured. The same 14 repositories are used for both seeds, so win counts are descriptive, not 28 independent trials.
