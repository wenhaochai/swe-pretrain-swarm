# Multiplicative suffix histogram on a causal unigram

**The tilt beat the raw unigram in all 24 sessions, but lost to cap80 additive in all 24, in both buckets.** The tilt's zero oracle floor does not imply a better prediction with the observed unigram base. Because `Σ R≤4` and `Z≥1`, the tilt can raise any target to at most `5p(y)`; additive can assign a rare target historical mass independently of its unigram probability.

| Readout or loss term | Argument bits / byte | Other bits / target |
|---|---:|---:|
| Raw unigram | 2.977310 | 10.010233 |
| Cap80 additive | 1.070128 | 5.396633 |
| Multiplicative tilt | 2.511709 | 8.937484 |
| Normalization cost, `+log₂ Z` | +0.010162 | +0.028708 |
| True-target bonus, `−log₂(1+R_y)` | −0.475763 | −1.101457 |
| Net change, tilt minus raw | −0.465601 | −1.072749 |

The two signed terms add to tilt minus raw; `aggregate.json` stores the bonus as a positive amount to subtract. Denominators: 387,815 argument bytes (123,546 targets) and 787,845 other targets. In each bucket, session W/T/L was 24/0/0 for additive vs raw, 24/0/0 for tilt vs raw, and 0/0/24 for tilt vs additive (lower loss wins; tie tolerance 1e−9 total bits). Both historical pooled controls reproduced; maximum per-session/bucket replay discrepancy was 2.91e−11 bits.

## What was held fixed

`run.py` uses the fingerprinted `/workspace/hydra-histlong46` setup: same 24 whole train sessions, same in-memory tokenizer refit on 64 separate train sessions, same vocabulary (14,592), no development data. The inherited selection excludes the earlier 76 rows, their normalized repository aliases and duplicate texts. The argument mask is the intersection of assistant, tool-call and tool-argument token masks; its rate is per original argument byte. Other is the complement among scored non-EOS targets, measured per target. The 50 windows have length 32,768 and stride 16,384. Each window starts with empty history; overlapping prefixes warm the counts, but do not incur a second loss. EOS clears history. The current input is visible before predicting its successor; the query does not update counts.

## Readouts and exact normalization

* **Raw:** `p(t)=(f[t]+1/V)/(n+1)`, with `f` the visible unigram counts and `n` their sum.
* **Additive:** start at `A=1, B=0`. For each matching suffix of order 1, 2, 4, 8 in that order, let `h(t)` be its historical continuation counts and `d=sum h`. Update `A←4A/(d+4)` and `B(t)←(h(t)+4B(t))/(d+4)`. If `A<1/5`, rescale `B←.8 B/(1−A)` and set `A←.2`. Thus `q_add(t)=A p(t)+B(t)` uses the full recursive histogram and at most 80% additive history mass.
* **Tilt:** use the **post-cap** `R(t)=B(t)/A`. Set `Z=1+Σ p(t)R(t)` and `q_tilt(t)=p(t)(1+R(t))/Z`. The implementation folds `E_p[B]` alongside `B(y)` by linearity, using `E_p[h]=(Σ_{t:h(t)>0} f[t]h(t)+d/V)/(n+1)` for each matching suffix. This sums all nonzero entries with the current base, not a sample, top-k, or target-only approximation. It uses ordinary double precision after the integer dot product. No dense corpus-by-vocabulary array or persisted histogram is needed.

## Why the tilt's oracle-base floor is zero

Fix a history and target `y`. The histogram fixes `R≥0` independently of the base. For **any** base distribution, `Z=Σ_t p(t)(1+R(t))` is at least the numerator `p(y)(1+R(y))`, so tilt loss is nonnegative. If the oracle base is the point mass at `y`, `Z=1+R(y)`, the numerator is identical and the loss is **exactly zero**, including when the histogram has no support for `y`. For strictly positive bases the same value is the infimum by continuity. The normalizer must be recomputed for the oracle base, not frozen at the empirical unigram's value. In contrast the additive oracle loss is `−log2(A+B(y))`, positive whenever any additive mass goes to a wrong token. This is a theoretical floor, not an achievable causal prediction or a guarantee of lower measured loss.

## Verification and reproduction

`run.py` replays the pinned historical scorer for raw and cap80 additive at every scored position and checks each session/bucket and the historical pooled loss. `check.py` also reconstructs dense distributions with exact fractions from visible substrings on a four-symbol vocabulary. Exhaustive short prefixes and directed tests exercise order 8, EOS resets, unseen targets and the exact cap boundary. It compares sparse probabilities, normalizers and bonuses on 13,556 queries and checks the point-mass floor, loss accounting and saved aggregates.

```sh
taskset -c 28 python3 -IB /workspace/hydra-tiltlong46/run.py
taskset -c 28 python3 -IB /workspace/hydra-tiltlong46/check.py
```

Only source, checker, this note and anonymous pooled aggregates are retained here. No official evaluation or publication.
