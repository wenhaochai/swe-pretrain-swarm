# Confidence-gated additive history on the matched train panel

**Fixed cap80 additive had the lowest pooled loss in both buckets.** Gating increased loss by 0.009153 bits per argument byte and 0.010395 bits per other target versus fixed additive. It still beat raw and tilt in every session in both buckets.

| Readout | Argument bits / literal byte | Other bits / target |
|---|---:|---:|
| Raw prefix unigram | 2.977310 | 10.010233 |
| Fixed cap80 additive | 1.070128 | 5.396633 |
| Multiplicative tilt | 2.511709 | 8.937484 |
| Confidence-gated additive | 1.079281 | 5.407029 |

| Session W/T/L (first model vs second) | Argument | Other |
|---|---:|---:|
| Gate vs raw | 24/0/0 | 24/0/0 |
| Gate vs additive | 0/0/24 | 1/0/23 |
| Gate vs tilt | 24/0/0 | 24/0/0 |
| Additive vs raw | 24/0/0 | 24/0/0 |
| Tilt vs raw | 24/0/0 | 24/0/0 |
| Tilt vs additive | 0/0/24 | 0/0/24 |

Mean effective history mass per **target** fell from 0.749675 to 0.721271 on arguments and from 0.692440 to 0.668116 on other tokens (fixed additive → gate). All three controls reproduced their archived pooled bits, and the maximum observed session/bucket difference against the replay scorer was 0 bits.

## Experiment

The only new readout is `q_gate = (1-g) p + g q_add`, where `g = 1 − max_v p(v)`. The maximum is over the **original full prefix unigram**, not the additive distribution, the queried target, or the suffix continuations. Given `n` visible non-EOS tokens since the last reset, `p(v) = (f[v] + 1/V)/(n+1)`. Only one unigram count increments per input, so `peak = max(peak, f[x])` maintains the exact maximum, and `max_v p(v) = (peak + 1/V)/(n+1)`. On EOS the tables, counts and peak reset before the next prediction: the base is uniform, not a point mass on EOS.

For the additive control, start with `A=1, B=0`. At each matching suffix length (1, 2, 4, 8 in order), its previous continuation histogram `h`, of total count `d`, updates `A ← 4A/(4+d)` and `B ← (h+4B)/(4+d)`. Finally, if `A<.2`, rescale `B` to total mass `.8` and set `A=.2`. The resulting `q_add=A p+B` has fixed-rule history mass `1−A`, **not** a constant `.8` at every target. The gate reduces this mass to `g(1−A)` without changing its relative allocation. The tilt control uses `R=B/A` and normalizes `p(v)(1+R(v))` over the full vocabulary. No parameter was fit or swept for the gate.

**Point-mass floor.** Hold the history and true target `y` fixed and let the base be the oracle point mass on `y`. Its maximum is 1, hence `g=0`, `q_gate(y)=1` and the loss is exactly 0 bits, even if every historical continuation is wrong. This is the minimum because the gate mixes normalized distributions. For strictly positive bases approaching that point mass the loss tends to zero. In contrast, fixed additive has oracle loss `−log₂(A+B(y))`, positive if any histogram mass is misplaced. Gate confidence is not correctness: a point mass on a *wrong* target also disables history and gives the true target zero probability. The empirical smoothed base is not an oracle.

## Data, units and checks

`run.py` fingerprints `/workspace/hydra-tiltlong46/{run.py,model.py,aggregate.json}` and executes only its setup prefix, preserving its transitive pins and in-memory tokenizer refit. The 24 whole train sessions are separate from the 64 train tokenizer-fit sessions; selection excludes the earlier 76 rows, their normalized repository aliases and duplicate texts. Vocabulary: 14,592. The 50 windows of length 32,768 (stride 16,384) each start with empty counts; overlapping prefix inputs warm history but no target is scored twice. The current input is visible when predicting its successor. No development data, official evaluation, or network calls are needed.

Argument targets intersect the assistant, tool-call and tool-argument masks. Their bits are divided by **387,815 literal argument bytes**, not by the 123,546 argument targets. Other loss is per target over the remaining 787,845 scored non-EOS tokens. Both history-mass means divide by the number of targets in their own bucket, including zero-history positions. W/T/L compares total bits per session and bucket (lower wins; tie within `1e−9` bits).

On the panel, the runner replays all three old probabilities against the pinned scorer at every query, then checks each session/bucket's loss and the archived pooled bits, W/T/L and denominators. Independently, `check.py` enumerates dense distributions with rational arithmetic from visible substrings and compares every token, including EOS, to the sparse scorer. Its 13,716 queries cover short prefixes exhaustively over two symbols plus EOS, peak changes and resets, absent and tied modes, high-order matches and the exact cap boundary. It also recomputes the gate under oracle point masses and verifies the aggregate accounting.

To reproduce with the pinned workspace and local train data:

```sh
taskset -c 28 python -IB /workspace/hydra-gatelong46/run.py
taskset -c 28 python -IB /workspace/hydra-gatelong46/check.py
```

The runner writes only `aggregate.json`; no session IDs, text, counts by session, tokenizer or per-target predictions are retained.
