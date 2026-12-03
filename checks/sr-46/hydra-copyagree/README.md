# Does agreement identify a better-supported copy candidate?

Yes on this 12-session training panel, but weakening all non-agreements also weakens many correct first matches. This is a deterministic copy-mixture diagnostic, not a neural BPB measurement.

Both policies predict the same most recently observed successor of the longest matching 8-, 4-, or 2-token suffix, in that order. The gate uses the **two latest occurrences** for that selected suffix (not two distinct token values, an all-time majority, or a shorter suffix). First = one observed successor; agree/conflict = two or more observations, classified by the latest two. At each input position register the current non-EOS token as the successor of earlier suffixes, then query the updated table for the following position. EOS clears all state, is never stored, and has no prediction after it from the table. Each window starts with an empty table. Inactive positions use the base distribution unchanged.

## Pooled results

Coverage is active count divided by **all** eligible targets in that bucket. The two right columns are additive wrong-copy floor contributions per **all** 134,943 literal argument bytes or **all** 391,369 other non-EOS targets, respectively. There are 39,800 argument targets. Costs are not normalized by subgroup size.

| Bucket | Confidence | Active | Hits | Coverage | Constant .8 floor | Gated floor |
|---|---|---:|---:|---:|---:|---:|
| Argument | First | 8,692 | 6,820 | 21.84% | .032211 | .004466 |
| Argument | Two agree | 18,616 | 16,770 | 46.77% | .031764 | .031764 |
| Argument | Two conflict | 4,597 | 1,112 | 11.55% | .059965 | .008314 |
| Argument | **All active** | **31,905** | **24,702** | **80.16%** | **.123940** | **.044544** |
| Other | First | 90,109 | 61,277 | 23.02% | .171056 | .023716 |
| Other | Two agree | 131,103 | 114,677 | 33.50% | .097453 | .097453 |
| Other | Two conflict | 59,470 | 12,770 | 15.20% | .277063 | .038414 |
| Other | **All active** | **280,682** | **188,724** | **71.72%** | **.545572** | **.159583** |

Inactive: 7,895 argument and 110,687 other targets. Active coverage and hits never change; high-weight coverage falls from 80.16% to 46.77% on argument targets and from 71.72% to 33.50% on others. Agreement precision was 90.08% on arguments and 87.47% on others; conflict precision was only 24.19% and 21.47%.

## Probability gained and opportunity lost

For base true-token probability `p`, the mixture gives `(1-w)*p + w*hit`. A miss therefore costs at least `-log2(1-w)` bits of absolute NLL, exactly that many extra bits over the same base with positive `p`. A downweighted miss gets `0.8p` instead of `0.2p`: four times the true-token probability and exactly two bits saved for positive `p`. A downweighted hit gets `0.2+0.8p` instead of `0.8+0.2p`: it loses `0.6(1-p)` probability and costs between zero and two additional bits. Agree and inactive are unchanged.

| Bucket | Wrong downweighted (first + conflict) | Correct downweighted (first + conflict) | Miss bits saved / denominator | Possible hit bits lost / denominator |
|---|---:|---:|---:|---:|
| Argument | 1,872 + 3,485 = 5,357 | 6,820 + 1,112 = 7,932 | .079396 | 0 to .117561 |
| Other | 28,832 + 46,700 = 75,532 | 61,277 + 12,770 = 74,047 | .385989 | 0 to .378400 |

Summing across examples, the true-label probability gained on misses is `sum(0.6p)` (at most 3,214.2 argument / 45,319.2 other); the probability lost on hits is `sum(0.6(1-p))` (at most 4,759.2 / 44,428.2). These are bounds, not realized probability masses. On arguments the lower wrong-copy floor does **not** establish a net improvement. For other tokens only, even the maximum hit cost is less than the miss savings on this panel given the same positive base probabilities. No trained predictor, fitted gate, dev set, or performance extrapolation.

## Reproduction and checks

Run sequentially on the original workspace:

```
timeout -k 5 360 python3 -IB /workspace/hydra-copyagree46/run.py
timeout 20 python3 -IB /workspace/hydra-copyagree46/check.py
```

Reuses the SHA-pinned setup in `/workspace/hydra-copyspan46/run.py`: one CPU, tokenizer refit on 64 disjoint train repos, 12 full sessions from other train repos, source and tokenizer digest parity. Parse assistant/call/argument spans on the whole text, intersect their last-character token masks, and count literal argument bytes. 32,768 window, exact 16,384 stride, no synthetic BOS; score only the previously unscored tail, target j at input j−1. Checked complete nonduplicated coverage after token zero, 32K forward work, and per-session/order/bucket counts including rotated hits against the pinned prior results. Every window's candidate and order also matched the original lookup pointwise. Checker compares the new classifier with an independent backward-prefix/occurrence scan, changes futures, interleaves independent rows, tests EOS resets, and recomputes policy arithmetic. Only pooled aggregates and provenance are saved; no text, labels, prediction traces, fitted tokenizer, or trained outputs.

**Post hoc alternative, not the prespecified gate:** `conflict_only.py` uses the already-verified aggregate cells to consider .8 on first match or agreement, .2 only on conflict. On the conflict-only subset, wrong/correct = 3,485/1,112 argument and 46,700/12,770 other. Compared with uniform .8, any softmax base on these same tokens saves exactly 2 bits per downweighted miss and loses at most 2 per downweighted hit. Therefore on this panel only, conflict-only minus uniform .8 is bounded within [−.0516514, −.0351704] arg BPB and [−.2386495, −.1733914] other BPT (rounded). This is a mathematical contrast, not measured neural loss or dev; comparison with weaker constants and confirmation on new data are still needed. Unlike the prespecified downweight-first-and-conflict gate, the conflict-only gate has a strictly negative upper bound for arguments as well. Wrong-copy arg floor .07229 is not an achieved score.
