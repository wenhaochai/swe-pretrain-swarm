# Matched-window calibration on a disjoint 12-repository panel

**Result:** On both checkpoints, residual beat the matched prior on all 12 repos for argument bits, non-argument bits and total bits. Relative to raw, residual improved argument bits on all 12 but increased non-argument bits on all 12; raw retained the lowest pooled total loss. Residual beat raw on total bits in 4 of 12 repos per checkpoint.

Shared check denominators: 384 windows, 9,843 argument targets, 12,188 literal argument bytes, and 14,287 non-argument targets. The fit denominators were 360 windows, 9,785 argument targets, 11,994 literal argument bytes, and 12,888 non-argument targets.

| Checkpoint | Arm | Argument bits/literal byte | Non-argument bits/token | All bits |
|---|---|---:|---:|---:|
| 4601 | Raw | 4.124121 | 4.907304 | 120,375.44 |
| 4601 | Matched prior | 4.057659 | 5.060768 | 121,757.94 |
| 4601 | Residual | 3.997351 | 5.030931 | 120,596.62 |
| 4602 | Raw | 4.128512 | 5.020165 | 122,041.41 |
| 4602 | Matched prior | 4.068867 | 5.186707 | 123,693.84 |
| 4602 | Residual | 4.017760 | 5.144304 | 122,465.14 |

One bounded run on CPU 46 completed every inference and validation through pooling. Final JSON serialization then stopped at a NumPy win-count integer. All per-repo sums were already printed and saved; the two copies were checked for exact agreement. The saved sums were used to finish the win counts without rerunning inference. Both the executed and serialization-corrected source digests are recorded in `results.json`.

## Question and fixed comparison

Does the model-specific residual correction transfer better than a corpus prior when both biases see **exactly the same scored fit targets**? This is a paired, train-only diagnostic, not an official benchmark or a new training run. The two frozen checkpoints score the same panel, not two independent repository samples. No coefficient sweep, gate, or update on check data.

For class `i`, let `O_i` count argument targets and `A_i` count all scored targets on the original 360 fit windows. Let `E_i` be the sum of the frozen raw checkpoint's softmax probabilities for `i` at those same argument positions. Add one constant vector to every output row, including at non-argument positions:

- **Raw:** zero bias.
- **Matched corpus prior:** `0.5 * [ln((O_i+1)/(sum(O)+513)) − ln((A_i+1)/(sum(A)+513))]`. Unlike the earlier six-repository experiment, this does **not** count the entire fit corpus.
- **Residual:** `0.5 * ln((O_i+1)/(E_i+1))`. Only `E` is checkpoint-specific. All arms normalize over all 513 classes; BOS, padding and unscored overlap are excluded as targets.

## Selection and independent checks

`confirm.py` pins its references and uses only the `panel` selection function from `weighted-prior46/test_prior.py`, not its training code. In scan order, take the first 12 distinct eligible held-fold repos with distinct texts after excluding every repo and text seen in the initial 2,048 main-train records. A second implementation replays the predicate from scanned `(repo, text hash)` metadata, including fold computation, checking exact ordered indices, repo and text disjointness, and the stopping row. All five full-document check denominators must also match the earlier weighted-prior aggregate. Repository numbers in the report are ordinals, not published repository names. These repos were used in the weighted-prior diagnostic; they are disjoint from the fit, not previously untouched by researchers.

Using the pinned `residual-calibration46/experiment.py:panel`, enumerate BOS-prefixed windows of up to 127 lexical tokens with stride 63. Stratify by whether any **new scored target** ends inside an argument; within each document/stratum take at most 2 windows on fit, 16 on check, by the original `rescal46/{split}/{text_sha256}/{first_scored_index}` SHA-256 ranks. Reuse `fit` and `check` salts. Fit uses 90 documents from 70 repos in the original prefix. The script checks the ordered fit text digest, vocabulary digest, original fit selection digest and all original fit denominators. Separately it reconstructs ranks with explicit stride arithmetic, labels via token-end binary search, and literal-byte denominators by interval intersection rather than a dense byte mask. Classwise fit counts from this path must match the actual selected scored targets. The two pinned main-only checkpoints are loaded with strict parameter matching; an independent float64 log-normalization/reduction must reproduce each applied float32 residual bias exactly. `results.json` records count and bias digests, not the vectors.

Scores are negative log probabilities in bits, summed across selected targets. Argument bits/literal byte divides last-byte-labelled token losses by the literal UTF-8 argument bytes intersecting the scored intervals (not by the lengths of the labelled tokens). Non-argument bits/token covers every other scored lexical target. Global rates are ratios of sums. A repo win means a strictly smaller sum on that repo; ties are separate. Sampling is stratified without frequency reweighting: these numbers describe the selected windows, not the corpus's natural argument prevalence.

## Reproduce / inspect

Copy `confirm.py` and `report.py` to a fresh directory in the same environment, leaving `/workspace/{residual-calibration46,weighted-prior46,argprior-diag46,extra-fixedtoken46}`, the local judge and main train file in place. The inherited audit guard allows only `/data/train/sessions.jsonl.gz` under `/data`. No GPU, dev data, external download, scheduler or training is needed. Run from outside the data directories; substitute any available nonzero CPU for 46:

```sh
timeout -k 5s 540s taskset -c 46 python -I -B /path/to/fresh/confirm.py
taskset -c 46 python -I -B /path/to/fresh/report.py
```

The first command is the single bounded experiment and refuses to overwrite its result. `report.py` alone needs only Python's standard library, `confirm.py` and `results.json`; it checks the source digest, counts, pool reconstruction and pairwise win/tie/loss tallies, then prints all per-repo denominators, arm sums and paired results. No texts, token sequences, vocabulary, weights or fitted vectors are exported.

Run note: a NumPy integer in the final win-count summary initially prevented complete JSON serialization after the scores had been written. Win counts were reconstructed from the saved per-repo sums and checked by `report.py`; no inference was rerun to select the result.
