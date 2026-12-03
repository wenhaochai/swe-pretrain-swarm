# Neural-backed suffix counts on the matched 32-repo panel

## Verified results

Cap80 beat historical conflict-only and raw on both pooled metrics at both ages for both seeds. Against uncapped it traded a small increase in argument BPB for lower other-token BPT at every checkpoint. At age 256 this cost 0.001952 / 0.001912 argument BPB while saving 0.092018 / 0.095427 other BPT (46211 / 46212). The two metrics should not be combined into an overall win.

The cap activated on **526 / 2,791 argument targets (18.85%)** and **12,426 / 29,913 other targets (41.54%)**, identically for each seed and age. All **512** raw/conflict-only per-repo sums matched the pinned historical results exactly (2 seeds × 2 ages × 2 arms × 2 buckets × 32 repos). Both pinned single-CPU workers exited 0 under the 1,800-second cap (354.8 / 357.6 timed harness seconds).

| Seed | Age | Bucket | Raw | Conflict-only | Uncapped | Cap80 |
|---:|---:|---|---:|---:|---:|---:|
| 46211 | 96 | Arg BPB | 1.7725583 | 1.2365324 | 1.1974662 | 1.2005699 |
| 46211 | 96 | Other BPT | 6.4968633 | 4.2140034 | 4.0946570 | 4.0207965 |
| 46211 | 256 | Arg BPB | 1.3995599 | 0.9122392 | 0.8822168 | 0.8841683 |
| 46211 | 256 | Other BPT | 5.2741594 | 3.6859615 | 3.6665431 | 3.5745248 |
| 46212 | 96 | Arg BPB | 1.7754496 | 1.2373761 | 1.1949925 | 1.1981522 |
| 46212 | 96 | Other BPT | 6.2678553 | 4.2298039 | 4.1116017 | 4.0357907 |
| 46212 | 256 | Arg BPB | 1.3805512 | 0.9154256 | 0.8812866 | 0.8831984 |
| 46212 | 256 | Other BPT | 4.9849796 | 3.5584764 | 3.5851017 | 3.4896745 |

Paired differences are cap80 minus comparator; negative favors cap80. Parentheses give cap80 W/T/L across repos.

| Seed | Age | Bucket | vs raw | vs conflict-only | vs uncapped |
|---:|---:|---|---:|---:|---:|
| 46211 | 96 | Arg BPB | -0.5719884 (31/0/1) | -0.0359625 (25/0/7) | +0.0031036 (11/3/18) |
| 46211 | 96 | Other BPT | -2.4760667 (32/0/0) | -0.1932068 (32/0/0) | -0.0738604 (30/0/2) |
| 46211 | 256 | Arg BPB | -0.5153916 (31/0/1) | -0.0280709 (23/0/9) | +0.0019515 (12/3/17) |
| 46211 | 256 | Other BPT | -1.6996346 (32/0/0) | -0.1114367 (31/0/1) | -0.0920183 (30/0/2) |
| 46212 | 96 | Arg BPB | -0.5772974 (31/0/1) | -0.0392239 (25/0/7) | +0.0031597 (10/3/19) |
| 46212 | 96 | Other BPT | -2.2320646 (32/0/0) | -0.1940132 (32/0/0) | -0.0758110 (30/0/2) |
| 46212 | 256 | Arg BPB | -0.4973529 (31/0/1) | -0.0322273 (25/0/7) | +0.0019117 (13/3/16) |
| 46212 | 256 | Other BPT | -1.4953051 (32/0/0) | -0.0688018 (27/0/5) | -0.0954272 (30/0/2) |

## Design

This is a paired, train-corpus-only readout experiment, not a new split or a dev estimate. `run.py` pins and reuses `/workspace/hydra-conflictconfirm46/run.py` up through model construction and the training schedule. Its 32 scoring repos are the historical **fresh** panel (eligible `[1800,3000)`, first 78 scanned); the same anonymous repo ordering is used in every result. The original 14 and preceding transfer 32 are not additional evaluation panels for this experiment. Fresh docs are added only after tokenizer fitting and do not participate in optimizer updates. Two matched scratch trajectories (46211 on CPU 25; 46212 on CPU 29) use the same S2 tokenizer (2,048 types), width-32 six-layer H2a, scaled projection AdamW, 1,469 fit windows, batch 2, context 160, and scoring at updates 96 and 256 as the historical harness. Four readouts share each neural forward pass; no histogram parameters are fitted or tuned.

Each repo starts with empty tables. EOS clears them and the current suffix. Otherwise, first register the already visible input `x` as a successor of each available *previous* suffix of length 1, 2, 4 and 8; append `x` to the suffix; then query those lengths in ascending order. Thus a just-visible continuation can count in a new prediction (e.g. repeated tokens), but the token being scored cannot. Missing contexts have zero counts. Scoring uses only the target column; counter lookups do not insert missing targets. There is no unigram table, unseen-token constant or fallback other than the neural distribution.

- **Raw:** unmodified neural NLL, using the historical cross-entropy path.
- **Conflict-only:** historical last-successor copy from the longest matching 8/4/2 suffix. Copy weight is .2 when the two latest successors of that suffix conflict, .8 on other active predictions, zero when inactive.
- **Uncapped:** start `q=p`, the neural next-token distribution. At each of the four lengths, update `q=(h+4*q)/(d+4)` with successor count vector `h` and total `d` for that suffix. Equivalently `q=A*p+B`; `A` starts at 1, `B` at zero, and the update gives `A'=4*A/(d+4)`, `B'=(h+4*B)/(d+4)`. The vector `B` has total mass `1-A`.
- **Cap80 (primary):** if `1-A > .8`, score `.2*p + (.8/(1-A))*B`; otherwise score uncapped `q`. The implementation compares the integer product of `(d+4)` against `5*4**4`, so equality does not activate the cap. Only the observed target's component of `B` is required for NLL; neither counts nor cap activation use the target to decide the mixture.

Argument BPB is pooled summed bits / 7,456 literal UTF-8 argument bytes (2,791 lexical targets). Other BPT is pooled bits / 29,913 other non-EOS targets. The historical parser, crop, token alignment, causal shift and at-most-1,024-token scoring windows are unchanged. Lower is better in either bucket; they have different units. W/T/L compare cap80 with its comparator on each of the 32 repos in that bucket, using unrounded paired bit sums and exact ties. The seeds and ages share the same repos and activation decisions, not independent evaluation samples.

## Reproduction

`46211.json` and `46212.json` are aggregate-only results: anonymous ordered repo bit sums per arm/age/bucket, corpus denominators, panel selection counts, per-repo cap activations (same at both ages), hashes and run metadata. No text, repo names, token IDs, fitted model or per-position trace is written. `check.py` uses the standard library only. It checks a slow full-prefix oracle on synthetic sequences (including EOS, counterfactual labels and the exact threshold), verifies historical raw/conflict hashes across all repo sums and both ages, checks panel/denominator identity, and prints rates, paired deltas, W/T/L and activations.

```
python3 -IB /workspace/hydra-histneural46/check.py
```

To repeat the training without overwriting results, copy `run.py` and `check.py` into a new empty directory, set `S` to its absolute path and use the pinned harnesses and train corpus from the original workspace. Start these commands concurrently (one per terminal):

```
timeout -s KILL 1800 taskset -c 25 python3 -IB "$S/run.py" "$S/46211.json" 46211
timeout -s KILL 1800 taskset -c 29 python3 -IB "$S/run.py" "$S/46212.json" 46212
```

No official scoring, dispatch, publication, or production artifact changes are part of this experiment.
