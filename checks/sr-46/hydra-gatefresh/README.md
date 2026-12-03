# Fresh whole-session replication of the confidence gate

**Primary comparison:** at optimizer update 256, pooled argument bits per literal UTF-8 argument byte for the fixed confidence gate minus additive cap80. Negative favors gate. Other non-EOS bits/target and unadjusted neural probabilities are comparators. This is a deterministic train-corpus check, not a dev/official result, nor 64 independent repos. No sweeps, refits on the new sessions, checkpoint selection, publication or dispatch.

## What is held fixed

One unbranched scratch trajectory for each seed: 46211 on CPU 25, 46212 on CPU 29, single-threaded. `run.py` loads the SHA-256-pinned `/workspace/hydra-gateneural46/run.py` up to, but not including, its training loop. Its transitive pins supply the original S2 tokenizer (2,048 types; same 110 fit texts), 1,469 fit windows (context 160, batch 2), six-layer width-32 H2a, scaled projection AdamW, initialization, and 256-step NumPy minibatch schedule. The only change to loader setup is one reference to its already-fit codec. The new selector and codec run after model, optimizer and schedule construction, and do not use training RNG. Scores use inference mode. No serialized checkpoints or fitted tokenizers required. Historical originals and the new panel are scored on the **same** models, not separate reproductions.

The original panel's cached reference bit sums and its source are pinned separately. Both checkpoints (96, 256) run the original four-arm scoring function and compare all numbers exactly; only raw/cap80/gate are retained as controls. This gives 384 requested sums per checkpoint (2 seeds × 32 repos × 3 arms × 2 buckets), or 768 in total. The old tilt readout is checked incidentally and is not an arm in the fresh study. No new-panel losses are measured before update 256.

## Selection and identity audit

All session reads are from `/data/train/sessions.jsonl.gz`. The historical selectors are replayed **before** excluding any rows for the new panel. This matters, for instance, because adding S3 or the diagnostic-fit exclusion to the *original gate* selector would silently select a different historical 32. Cohorts below can overlap each other. Both repository fields are stripped and case-folded and compared cross-field. Exact text matching is by SHA-256 of UTF-8, computed in memory only (also check exact text against old neural crops). This checks observed aliases, not unknown external renames or near-duplicate documents.

| Exclusion cohort | Selected source rows | Distinct alias strings | Basis |
|---|---:|---:|---|
| Diagnostic tokenizer fit | 64 | 128 | pinned first-768-raw selector, size/hash side and text deduplication |
| Diagnostic evaluation | 12 | 24 | complementary side of same selector |
| Long-session evaluation | 24 | 48 | raw rows from 768, excludes preceding 76; all 24 byte counts and stop point checked against archive |
| S2 fit and evaluation | 240 | 332 | all selected docs in eligible `[220,460)`, not just scored repos or rows yielding training windows |
| S3 fit and evaluation | 240 | 330 | additionally exclude sibling Stage-5 panel in eligible `[480,720)` |
| Old neural transfer | 32 | 64 | eligible `[960,1600)`, replay and verify original repo-set fingerprint in memory |
| Original gate panel | 32 | 64 | eligible `[1800,3000)`, reproduce original filters, alias counts and stop after 78 eligible rows |

Fix the subsequent range to eligible `[3000,6000)`, where eligible-range indices count rows with at least 1,024 text characters, starting at zero. Scan in source order, require both aliases, reject any historical or within-panel alias/text match, require a complete rendered session (begin-of-text through final end-of-turn) and at least one nonempty argument in a parsed assistant tool call. No length ceiling, crop, favorable-repo replacement, or subsampling of tokens. Select the first 32, in acceptance order. Of 118 scanned, 85 were rejected for historical alias overlap and one for a within-panel duplicate (first applicable reason). The 32 accepted sessions had 64 alias strings and 32 distinct complete texts. Intersection counts are zero for every cohort and for legacy cropped texts (694 distinct historical aliases, 1,188 distinct historical text hashes including crops). No identities, corpus indices of individual sessions, fingerprints of fresh docs, tokens, strings or predictions are recorded.

## Prediction and accounting

Each whole rendered session is encoded by the actual fitted S2 codec, round-tripped, and aligned with `decode_offsets`. Argument targets intersect the last-character assistant, call and argument masks; literal bytes sum the UTF-8 lengths of the argument substrings, **not** the byte lengths of tokens assigned to that mask. No extra BOS. Append the historical model EOS and exclude EOS targets in both buckets; the first input has no loss. Rendered end-of-turn text is not the S2 model separator. Other targets are all remaining predictable non-EOS tokens, including context outside assistant turns.

Whole-session **coverage** is not unlimited model context. Use at most 1,023 inputs per forward, matching the original eval input bound. For a block starting at `lo`, output row `j-1-lo` scores global target `j` for `lo < j <= hi`. Reset neural and histogram history each block. The last target of one block is the first **input** of the next, not a second target. The code checks concatenated block targets and masks exactly reproduce the full shifted sequence, including the final excluded EOS. No omission of blocks with zero arguments. These 32 sessions have 2,410,486 lexical tokens, 2,371 blocks, 280,989 arg targets, **602,528 argument bytes** and **2,129,465 other targets**. The original study scored one cropped argument-bearing window per repo; this replication changes repo sample and coverage, not just the repo IDs.

For each row, `p` is the original full-vocabulary distribution. Causal successor histograms over suffix lengths 1, 2, 4 and 8 use only the visible block prefix, clearing at EOS. Additive smoothing and the historical 80% cap yield `q_add=A*p+B`, `sum(B)=1-A`. The gate uses the original function unchanged: `g=1-max(p)`, `q_gate=(1-g*(1-A))*p+g*B`. Neither labels nor masks choose `g`. Raw/add retain the original cross-entropy target arithmetic for exact control matching; gate uses full-vocab float64 softmax. Every realized gate row is checked for positivity, normalization and allowed mass.

Each JSON stores anonymous per-repo bit-sum and denominator arrays aligned by selection order, checkpoint controls, counts-only audit and provenance. Rates divide **sums** by **sums**. Repo W/T/L compare unrounded paired bit sums, lower wins, equality ties. For the both-seeds summary, sum the two seeds' losses **within each of the same 32 repos**, double its denominator, then pool. Don't average argument BPB with other BPT.

## Reproduce and check

The mounted historical workspace and same Python/CPU environment are assumed (Python 3.12.11, torch 2.10.0, numpy 2.5.5, tiktoken 0.14.0, regex 2026.11.25). No network, dev data, official scoring entry point or historical retraining is needed for any checker.

```sh
S=/workspace/hydra-gatefresh46
python -IB "$S/check.py"                # result checks, exact replay, rates and W/T/L
python -IB "$S/check.py" --oracle       # independent rational dense-prefix/EOS/point-mass oracle
taskset -c 28 python -IB "$S/check.py" --selection  # refit S2 codec only, rerun selector, independently re-count by offsets
```

For a deliberate full reproduction, copy sources to a **new, empty** directory. Workers refuse existing trajectory outputs; do not delete the supplied records. Use the same versions and pinned dependencies.

```sh
S=/workspace/hydra-gatefresh46; NEW=$(mktemp -d)
cp "$S"/{run.py,panel.py,check.py} "$NEW/"
taskset -c 25 python -IB "$NEW/run.py" "$NEW/46211.json" 46211 > "$NEW/46211.log" 2>&1 & a=$!
taskset -c 29 python -IB "$NEW/run.py" "$NEW/46212.json" 46212 > "$NEW/46212.log" 2>&1 & b=$!
wait "$a"; ca=$?; wait "$b"; cb=$?; test "$ca" = 0 && test "$cb" = 0 && python -IB "$NEW/check.py"
```

## Execution status at protocol publication

The first workers saved only selection counts before interruption. Their files are not result records. A clean replay in a new directory uses identical source; no outcome or completed seed is asserted in this commit. The result checker requires both completed trajectories. For the selection-only check the per-seed denominator snapshots must already exist.

## Completed update-256 comparison

Both restarted seeds finished. All 768 historical control sums replayed exactly. On 602,528 fresh argument bytes, gate minus fixed cap80 was +0.017496 and +0.015062 BPB for seeds 46211 and 46212. Pooling the two runs on the same 32 repos gave +0.016279 BPB (2 repo wins, 30 losses); other loss increased by 0.011500 bits/target. Both readouts beat raw in every repo for both seeds and buckets. The gate's small argument advantage on the earlier cropped panel did not replicate here. The comparison changes coverage as well as repositories, so it does not isolate the cause of the reversal. No inference about official dev loss or GPU timing. `verification.txt` and `selection-audit.txt` contain the checked rates and independent denominator replay.
