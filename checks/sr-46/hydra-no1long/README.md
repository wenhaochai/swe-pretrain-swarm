# Does order one help on whole train sessions?

Omitting order 1 increased both losses on every session. A lower post-cap floor on unsupported targets did not compensate for the loss of order-1 continuation evidence. Positive deltas below mean omission costs bits.

| Pooled metric | (1,2,4,8) | (2,4,8) | Omit minus full | Omit W/T/L |
|---|---:|---:|---:|---:|
| Argument BPB | 1.07012761 | 1.19488482 | +0.12475721 | 0/0/24 |
| Other BPT | 5.39663334 | 5.90749642 | +0.51086308 | 0/0/24 |

Both historical denominators matched: 387,815 argument bytes (123,546 scored targets) and 787,845 other targets across 50 windows. Replayed full-arm bit sums were 415,011.5394110733 and 4,251,710.594086601 respectively, both differing from archived cap80 by 0.0 bits.

## Where the excess bits come from

A context is present if any order 2, 4 or 8 suffix has a completed continuation. True-token support is present only if one of those continuations is the observed target. Each partition separately sums to the overall delta; do not add the two partitions together. Contributions use the full bucket denominator.

| Partition | Group | Argument targets | Δ BPB | Other targets | Δ BPT |
|---|---|---:|---:|---:|---:|
| 2+ context | absent | 18,899 | +0.09446504 | 216,602 | +0.35931777 |
| 2+ context | present | 104,647 | +0.03029217 | 571,243 | +0.15154532 |
| 2+ true-token support | absent | 30,629 | +0.11985299 | 330,499 | +0.47475477 |
| 2+ true-token support | present | 92,917 | +0.00490422 | 457,346 | +0.03610832 |

## Floor on every zero-count-mass target

Each arm uses its own unsupported set, including unmatched contexts and inactive caps. The conditional mean and full-denominator contribution measure different things; neither is the actual loss.

| Bucket | Arm | Unsupported targets | Floor bits per unsupported target | Floor / full denominator |
|---|---|---:|---:|---:|
| Argument BPB | full | 19,165 | 1.518667 | 0.07504934 |
| Argument BPB | no1 | 30,629 | 0.525339 | 0.04149043 |
| Other BPT | full | 216,311 | 1.296889 | 0.35607443 |
| Other BPT | no1 | 330,499 | 0.412194 | 0.17291418 |

## Protocol

The only change between arms is whether order 1 is included before orders 2, 4 and 8. The paired replay reuses the `hydra-histlong46` panel, not its predictions: 24 whole train sessions from distinct repos, disjoint from the 64 tokenizer-fit and 12 earlier check sessions. The pinned loader refits the job-5 tokenizer in memory, checks its fingerprint, and checks lossless decoding and offsets. Both arms see identical 32,768-token windows with stride 16,384. Each window starts empty; its overlap warms the counts, and every eligible next-token position is scored once. EOS discards all state. Otherwise ingest the current input, record it as a continuation of each previous suffix, then query the next token without updating any counts from that query.

The causal base is `p(y)=(prefix_count(y)+1/V)/(n+1)`, `V=14592`. Starting at `q=p`, each suffix update is `q=(hit+4*q)/(total+4)`. Equivalently, `q=A*p+B`, where `A` is the product of `4/(total+4)` and the count masses `B` sum to `1-A` over the vocabulary. Apply the cap **once after all orders**: when `A<1/5`, use `.2*p+.8*B/(1-A)`; otherwise leave `q` unchanged. This preserves normalization. With no count mass on the true token, its probability is exactly `w*p(y)`, `w=max(A,.2)`. Its loss floor, even for a perfect base at that position, is `-log2(w)`. This is a count-model diagnostic, not a neural measurement.

Argument loss is the sum of target bits inside the intersection of assistant, tool-call and argument masks, divided by actual UTF-8 argument span bytes. Other loss is the sum of bits on the remaining scored non-EOS targets divided by their count. Session W/T/L compares paired bit totals separately for each bucket (tie tolerance `1e-9` bits); no per-session outputs are retained.

## Reproduce and check

```
taskset -c 28 python3 -IB /workspace/hydra-no1long46/run.py
taskset -c 28 python3 -IB /workspace/hydra-no1long46/check.py
```

`model.py` implements both arms. `check.py` independently reconstructs normalized dense distributions in rational arithmetic from visible prefix substrings. It checks every possible query (including unseen and EOS) on all length 1–7 prefixes over two tokens and EOS, and on longer directed cases exercising order 8, EOS resets, and the exact cap boundary. Earlier query labels deliberately do not track the actual stream. Both arms passed all 13,736 paired queries. `run.py` writes only `aggregate.json`; no dev set, official evaluation, publication, or saved tokenizer.
