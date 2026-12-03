# Fixed cap80 odds tilt on the historical fresh panel

## Results

The fixed tilt improved on raw but fell short of additive cap80 for both seeds, ages and buckets. The paired repo counts were identical at all four checkpoints: on arguments tilt won **31/32 vs raw** and **1/32 vs cap80**; on other tokens it won **32/32 vs raw** and **0/32 vs cap80**. No ties. This ranks the readouts on this panel only.

| Seed | Update | Bucket | Raw | Additive cap80 | Tilt | Norm. cost | Target bonus | Tilt − raw | Tilt − cap80 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 46211 | 96 | Arg BPB | 1.772558 | 1.200570 | 1.630152 | 0.094446 | 0.236853 | −0.142407 | +0.429582 |
| 46211 | 96 | Other BPT | 6.496863 | 4.020797 | 5.783044 | 0.261063 | 0.974882 | −0.713819 | +1.762248 |
| 46211 | 256 | Arg BPB | 1.399560 | 0.884168 | 1.273557 | 0.110850 | 0.236853 | −0.126003 | +0.389389 |
| 46211 | 256 | Other BPT | 5.274159 | 3.574525 | 4.742591 | 0.443314 | 0.974882 | −0.531568 | +1.168066 |
| 46212 | 96 | Arg BPB | 1.775450 | 1.198152 | 1.630897 | 0.092300 | 0.236853 | −0.144553 | +0.432745 |
| 46212 | 96 | Other BPT | 6.267855 | 4.035791 | 5.583099 | 0.290126 | 0.974882 | −0.684756 | +1.547309 |
| 46212 | 256 | Arg BPB | 1.380551 | 0.883198 | 1.256654 | 0.112956 | 0.236853 | −0.123897 | +0.373456 |
| 46212 | 256 | Other BPT | 4.984980 | 3.489675 | 4.493084 | 0.482987 | 0.974882 | −0.491895 | +1.003410 |

Cost and bonus are in the units of their row. The target bonus depends only on the prefix histogram and the observed target, so it stays the same across models. The normalization cost depends on the neural probabilities and grew from update 96 to 256 for both seeds in both buckets, reducing tilt’s improvement over raw. The absolute pooled dense-base roundoff was below 2.2e−8 in every row. All **512** historical raw/cap80 repo sums replayed exactly, and all **256** per-repo tilt decompositions passed. The independent dense prefix oracle passed, including changed futures, EOS, row isolation and normalization. Both workers exited 0 (399.2 and 399.5 timed harness seconds); no repeat runs or job submissions.

## What was scored

This is a paired readout comparison, not a new training objective or a new holdout. Each seed trains one H2a scratch model; raw, additive cap80 and tilt share its logits at updates 96 and 256. The pinned `/workspace/hydra-histneural46/run.py` setup preserves the S2 tokenizer (2,048 types), width-32 six-layer trunk, scaled projection AdamW, 1,469 fit windows, batch 2, context 160 and minibatch schedule. The 32 fresh train-corpus repos are those of the historical harness, not the original or transfer panel. They were selected after tokenizer fitting, excluded from model updates, and match historical alias-overlap checks, ordering and denominators. No dev data, strength sweep, seed selection or checkpoint selection.

For each repo the histogram starts empty. EOS clears the suffix and all counts; an EOS input uses raw probabilities. For each other visible input `x`, register `x` as a continuation of its *previous* suffixes, append `x`, and query the resulting suffixes. Only input IDs are passed to the histogram, never the next label. For orders **1, 2, 4, 8**, in that order, apply `q <- (h + 4*q)/(d+4)` to the full successor histogram `h` of total count `d`, starting at the base neural distribution `p`. Write the result as `A*p + B`. If `A < 1/5`, rescale `B` by `.8/(1-A)` and set `A=.2`. The strict comparison is made using the integer denominator product. All subsequent formulas use the **post-cap** coefficients. This is the historical cap80 additive comparator.

The primary readout instead multiplies the full neural distribution by the sparse odds `R=B/A` and renormalizes:

```
Z = 1 + sum_t p(t)*R[t]             # includes every candidate, not just the target
q_tilt(y) = p(y)*(1+R[y])/Z         # absent candidate => R[y]=0
```

`sum R=(1-A)/A <= 4`, so no further scale or smoothing is introduced. The measured tilt uses the float64 softmax of **all 2,048 logits**. The code also materializes and checks every realized tilted distribution for positivity and normalization. The replay arms use the historical target cross-entropy, including its original precision, and the historical target-only additive arithmetic. For each bucket and repo the bit difference decomposes as

```
tilt - historical raw = log2(Z) cost - log2(1+R[y]) bonus + dense roundoff
```

Here the expression denotes sums over positions, and `dense roundoff` is the summed difference between dense and historical base losses. It is not part of the readout effect. Reported argument BPB divides pooled bits by **7,456 UTF-8 argument bytes** (2,791 lexical targets); other BPT divides by **29,913 non-EOS other targets**. Do not average the two units together. Wins/ties/losses compare paired unrounded bit sums within each of the 32 repos; lower is better. Seeds and ages reuse the same panel.

## Reproduction and artifacts

`run.py` is the measured source. `check.py` verifies the kernel against an independent dense oracle and audits the saved aggregates. `46211.json` and `46212.json` hold the anonymous per-repo bit sums, component sums, denominators, panel-selection counts and provenance only. No logits, token sequences, repo names, model weights or per-position traces are saved.

Run the checker with `python3 -IB /workspace/hydra-tiltneural46/check.py`. For a deliberate reproduction, copy both Python files to a new empty directory `S`; the historical workspace and its pinned dependencies and corpus must remain available. The original experiment launched these two commands concurrently, once each; the runner rejects an existing output.

```
timeout -s KILL 1800 taskset -c 25 python3 -IB "$S/run.py" "$S/46211.json" 46211
timeout -s KILL 1800 taskset -c 29 python3 -IB "$S/run.py" "$S/46212.json" 46212
```
