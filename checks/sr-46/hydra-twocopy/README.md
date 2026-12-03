# Two witnesses on the fresh short-window panel

Train-only diagnostic of a prespecified change to **conflict-only**, using the scratch harness in `/workspace/hydra-conflictconfirm46`. The same two neural trajectories are retrained from scratch and evaluated without branching at updates 96 and 256. The two witnesses change the readout only; they never change the loss used for training. No weights or rules were fitted to this panel.

## Verified result

Splitting the conflict mass **slightly worsened pooled argument bits/byte and improved pooled other-token bits/target** at both ages in both seeds. At age 256 it cost just 1.232 / 0.797 argument bits in total but saved 267.335 / 216.726 other-token bits. Argument W/T/L favored the split by repo count (18/8/6); losses on the six losing repos outweighed the gains on the 18 winning repos. These are matched trajectories on a single short-window train-corpus panel, not independent replications on different repos or an official evaluation.

| Seed | Age | Argument Δ BPB | Argument W/T/L | Other Δ BPT | Other W/T/L |
|---:|---:|---:|:---:|---:|:---:|
| 46211 | 96  | +0.00018255 | 18/8/6 | −0.01871570 | 30/0/2 |
| 46212 | 96  | +0.00020326 | 18/8/6 | −0.01596394 | 28/0/4 |
| 46211 | 256 | +0.00016521 | 18/8/6 | −0.00893708 | 26/0/6 |
| 46212 | 256 | +0.00010693 | 18/8/6 | −0.00724523 | 23/0/9 |

The table below gives the signed contribution in bits from the target matching only the older witness, only the latest witness, or neither. Counts (in the headers) are the same for every row. The 25 older hits on arguments outnumbered the 9 latest hits, but at both ages the older hits saved fewer bits than the latest hits cost. The converse held on other tokens despite fewer older than latest hits.

| Seed | Age | Arg older (25) | Arg latest (9) | Arg neither (25) | Other older (268) | Other latest (362) | Other neither (1,117) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 46211 | 96  | −6.158 | +7.519 | 0 | −889.607 | +329.765 | 0 |
| 46212 | 96  | −5.878 | +7.393 | 0 | −782.671 | +305.142 | 0 |
| 46211 | 256 | −4.519 | +5.751 | 0 | −552.336 | +285.001 | 0 |
| 46212 | 256 | −5.315 | +6.112 | 0 | −473.646 | +256.920 | 0 |

Both CPU-capped workers exited 0 (407.2 and 414.1 seconds, respectively); the aggregate checker passed all 256 exact historical comparisons.

## Comparison

For each non-EOS input, register it as an observed successor of previous suffixes, then query the longest matching suffix (8, 4, 2 tokens). Use only observations inside the current window, up to and including this input; clear history at EOS. A **conflict** means that the latest and immediately preceding observations of the *same selected suffix* have different successor tokens. Do not skip backwards across repeated equal successors to find a distinct token. The scorer checks the latest token, suffix order and confidence against the verified lookup at every position. The witness identities and rule are determined before observing the target; target membership is used only to evaluate the probabilities.

Let `p` be the base neural probability of the target and `L`, `O` the indicators of a latest or older witness hit. On conflict the historical readout gives the target `.8*p + .2*L`, and the new readout gives it `.8*p + .1*L + .1*O`. The candidate events are disjoint there. A hit only on the older witness saves bits; a hit only on the latest witness costs up to one bit; neither gives exactly `.8*p` in both arms and **zero** bit change. On an inactive row both arms use `p`. On a first or agreeing observation both use `.2*p + .8*L`. The new arm copies the baseline bits directly on all non-conflict rows. Both arms use one shared neural forward pass per repo/age and log-space scoring.

## Matching and metrics

- The SHA-pinned parent runner is reused through panel selection, scratch model, optimizer and seeded batch schedule. Same train-only S2 split, 2,048-token vocabulary, 1,469 fit windows, batch size 2, training context 160, six-layer width-32 H2a model, scaled projection AdamW and 256 updates. One single-thread CPU worker per seed and no GPU. No dev, official evaluation or publication.
- The panel is **the same 32 repositories as the prior diagnostic**, not 32 additional ones. One held-out short window per repo, at most 1,023 lexical tokens plus separator. The inherited selector excludes the original repositories, the old transfer panel and the earlier long-window holdouts before taking distinct fresh repositories from eligible train rows `[1800,3000)`. Selection metadata and all denominators must equal the historical aggregates exactly.
- A rate is a pooled sum, not a mean of repo rates. Argument BPB uses 7,456 literal UTF-8 argument bytes (2,791 target tokens); other BPT uses 29,913 non-argument, non-EOS targets. All deltas are **two-copy minus conflict-only**; negative is better. For each metric, repo W/T/L compares the two bit sums using strict `<`, `==`, `>`; each repo has the same denominator in both arms. Group contributions are signed *total bits*, not rates.
- Each worker checks every new fresh conflict-only per-repo bit sum by exact equality with the pinned prior seed file before saving that age. The executable checker uses independently computed historical fingerprints: 32 repos × 2 buckets × 2 ages × 2 seeds = **256 sums**. It verifies completion, model and panel metadata, conflict counts and latest hits, group sign/bound constraints, exact zero on neither, and reconciliation to the separately accumulated per-repo differences. Only aggregate JSON is saved: counts and bit totals in anonymous matched repository order. No row-level traces, text, repo identities, model parameters, checkpoints or token IDs.

## Reproduce

`run.py` is the experiment source. The executable `check.py` needs only the standard library, `run.py` and both saved seed JSON files; it needs neither the corpus nor the historical workspace. Run `/workspace/hydra-twocopy46/check.py` (or `python3 -IB /workspace/hydra-twocopy46/check.py`).

To retrain on the original machine, place `run.py` and `check.py` in a **new, empty** `$STUDY` directory; leave the historical harnesses in place. Run the following in separate terminals. The runner refuses existing seed outputs and enforces its CPU pin. The inherited harness caps Torch, BLAS and tokenizer CPU parallelism.

```sh
timeout -s KILL 1800 taskset -c 25 python3 -IB "$STUDY/run.py" "$STUDY/46211.json" 46211
timeout -s KILL 1800 taskset -c 29 python3 -IB "$STUDY/run.py" "$STUDY/46212.json" 46212
```
