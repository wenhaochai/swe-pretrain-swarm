# Limiting the weight of suffix history

On the same 24 train-only whole sessions, reserving at least 20% of the prediction for the causal unigram reduced pooled loss in both buckets. Most of the gross saving was offset by worse predictions where history already supported the target. This is a comparison of count models on a historical diagnostic panel, not evidence of an improvement to a neural model or an official score.

| Readout | Argument bits / byte | Other bits / target |
|---|---:|---:|
| Raw unigram | 2.97730996 | 10.01023296 |
| Historical latest on unigram | 1.31744863 | 6.19637577 |
| Uncapped recursive suffix | 1.07977336 | 5.53819180 |
| Capped recursive suffix | **1.07012761** | **5.39663334** |

Capped minus uncapped: −0.00964575 argument BPB (19 session wins, 5 losses) and −0.14155846 other BPT (24 wins). Capped minus historical latest: −0.24732102 and −0.79974243 respectively, both 24 wins. All three alternatives beat the raw unigram on every session in both buckets; uncapped also beats latest on every session. No ties.

## Where the cap changes loss

Positive means capped cost more; both terms below use the **full** bucket denominator (387,815 argument bytes or 787,845 other targets). The cap activated on 105,462 / 123,546 argument targets (85.36%) and 576,024 / 787,845 other targets (73.11%). Outside those positions the two predictions are identical.

| True-target history on cap-active positions | Argument targets | Δ argument BPB | Other targets | Δ other BPT |
|---|---:|---:|---:|---:|
| No suffix supplied the target (`B=0`) | 9,453 | −0.07761107 | 84,858 | −0.29921376 |
| At least one suffix supplied it (`B>0`) | 96,009 | +0.06796532 | 491,166 | +0.15765530 |

On the active `B=0` subset, the uncapped probability of the target is `A*p` and the capped probability is `.2*p`. Even a hypothetical perfect `p=1` therefore pays at least `−log2(A)` uncapped or `log2(5)` capped. Averaged **per affected target**, uncapped → capped floors are 5.505969 → 2.321928 bits for arguments and 5.099911 → 2.321928 for other. As contributions to the full rates, these are 0.13420812 → 0.05659705 BPB and 0.54930632 → 0.25009256 BPT. The difference is independent of `p`, hence equals the first decomposition row. These floors concern only active zero-support targets; they are not empirical predictions using a perfect model.

## Method and checks

Use the pinned historical panel loader and runtime refit of the tokenizer, not saved fitted outputs. The 50 windows use length 32,768 and stride 16,384. Overlapping prefix tokens warm local history, but no target is scored twice. History starts empty at each window and resets at each EOS. Consume the current input before querying the next target; the queried value does not update history. `p=(count[target]+1/V)/(n+1)`, with `V=14592`. Starting at `q=p`, fold in orders 1,2,4,8 shortest first, `q=(hit+4*q)/(den+4)`. Track the resulting `q=A*p+B` explicitly. `A` is target-independent. Only if `1−A>0.8`, replace `q` with `.2*p+.8*B/(1−A)`, leaving the normalized historical distribution unchanged. The historical latest rule instead copies the newest continuation of the longest matching order in {2,4,8}: 20% mass if the last two continuations differ, 80% otherwise, 0% when unmatched.

The historical control is `/workspace/hydra-twolong46/countbase.py`. Before aggregating, the run compared raw unigram, raw suffix and historical latest-on-unigram bit sums in each session and each bucket against its frozen output. Maximum absolute discrepancy: 2.48e−9 bits or less. The checker independently enumerates dense distributions from visible prefixes using exact rational arithmetic: all length 1–7 prefixes over two tokens and EOS, all four possible target queries including an unseen token, plus directed longer cases covering order 8 and the exact threshold. All 13,556 queries passed; floor, normalization, and accounting identities also passed.

Reproduce on a single eligible core (28 used here):

```
taskset -c 28 python3 -IB /workspace/hydra-histlong46/run.py
taskset -c 28 python3 -IB /workspace/hydra-histlong46/check.py
```

`model.py` is the causal scorer; `run.py` writes only `aggregate.json`. No dev data, official run, publication, fitted output, session identity, or per-session record is part of the study output.
