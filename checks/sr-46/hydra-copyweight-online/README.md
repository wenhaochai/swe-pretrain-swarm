# Does choosing copy mass from past likelihood beat fixed 0.2?

Local scratch study. The unit of comparison is the same frozen model prediction at the same position, not separately trained models. Train once per seed (46211, 46212), evaluate after 96 and 256 optimizer steps, and keep neural parameters and exact copy candidates identical across readouts. No official evaluation, training on the held-out rows, model export, or external publication.

## Design

- Replay `/workspace/hydra-causalcopy46/run.py` (pinned SHA-256, including its training loop), `/workspace/hydra-causalcopy46/lookup.py`, and their pinned transfer/training parents. Scaled quiet projection, width 32, six layers, vocabulary 2048, batch 2, context 160, 1,469 available fit windows. Only training-corpus data. The original 14 repositories are held out of fitting. The 32 transfer repositories are disjoint from all 166 original repositories, including tokenizer sources. One held-out row per repository (up to 1,023 lexical IDs plus EOS); first token is context only. Both seeds use the same panels.
- Predict the most recently observed continuation of the longest exact matching suffix of order 8, 4 or 2. Without a candidate, every arm predicts the base distribution. Fixed uses `0.8 * base + 0.2 * point(candidate)` on a match. Raw uses base everywhere.
- Adaptive arms are Bayesian averages of constant-weight experts, **not** a posterior over whether the next token will copy. The prespecified weights are `0, .05, .2, .5, .8`, with uniform prior (initial predictive weight .31). For an observed token `x`, expert `h` assigns `(1-h) p_base(x) + h 1[x=candidate]` on an active prediction. Update each expert's log weight by the log of that likelihood divided by `p_base(x)`; the common divisor does not change its posterior. Inactive predictions supply no relative evidence. For the next prediction use the posterior mean of `h`, equivalent to averaging the full categorical expert distributions.
- **Global** shares one posterior across all active orders inside the current row/segment only. **Per-order** has independent posteriors for 2, 4 and 8; update only the actual selected order and consult only the current selected order. Neither consults a role mask. The now-visible token at position `i` may update evidence from prediction `i-1`; the loss at `i` is not read to choose its weight. Reset lookup and all priors on EOS and row entry. No history crosses windows, calls, panels, checkpoints or seeds. No tuned or hindsight arm.
- Pool argument bits over **literal argument bytes**, not target count: original 3,924 bytes (1,562 targets), transfer 7,962 bytes (3,002 targets). Pool other bits over **other non-EOS targets**: 12,746 original and 29,702 transfer. Deltas compare pooled bits over the same denominator. Strict repository wins are counts of negative within-repository bit-sum differences (ties not wins). Seed results are paired descriptions, not independent holdout samples.

## Checks and artifacts

All new files are in `/workspace/hydra-copyweight-online46`. `run.py` replays the scratch trajectory and saves atomically after each checked age. `online.py` implements the posterior update. `parity.py` uses a separate brute suffix search and a direct probability-product prefix oracle, checking both adaptive weights, dense distribution scoring in both buckets, future-label/loss perturbation, truncation, EOS and row/call isolation. `check.py` pins the causal-copy archives, verifies raw and fixed bit sums exactly at each repo/age/seed/bucket, verifies panel counts and prints absolute scores, contrasts and repo wins. `46211.json` and `46212.json` contain aggregate per-repository bit sums, denominator counts and provenance only; no learned parameters, posterior traces, tokenizer, prompts, logits or per-token predictions. `results.txt` is the checker-generated summary. Worker logs are local operational artifacts, not needed for publication.

Recheck in the campaign layout:

```sh
D=/workspace/hydra-copyweight-online46
python3 -IB "$D/parity.py"
python3 -IB "$D/check.py"
```

To regenerate rather than recheck, run `taskset -c 25 python3 -IB "$D/run.py" "$D/fresh-46211.json" 46211` and `taskset -c 29 python3 -IB "$D/run.py" "$D/fresh-46212.json" 46212` once each, using previously nonexistent outputs. The checker reads the canonical seed filenames. These single-CPU runs were bounded at two hours each. Use the same campaign source/data and Python environment as the pinned parent. Only sources and aggregate results are intended for sharing by the user.

## Observed results and interpretation

Both seeds completed both endpoints. All 736 archived per-repository bit sums matched exactly (368 raw, 368 fixed). Both Bayesian readouts improved both pooled buckets relative to fixed .2 at every panel, age and seed. Below are paired **changes vs fixed .2**, lower better. Within each column pair, values are in seed order 46211 / 46212; see `results.txt` for unrounded-to-this-table contrasts, absolute scores and repository wins.

| Panel | Step | Global arg BPB | Per-order arg BPB | Global other BPT | Per-order other BPT |
|---|---:|---:|---:|---:|---:|
| Original 14 | 96 | −.1579 / −.1564 | −.1560 / −.1539 | −.3541 / −.3307 | −.3571 / −.3339 |
| Transfer 32 | 96 | −.1311 / −.1308 | −.1240 / −.1230 | −.4152 / −.3868 | −.4180 / −.3900 |
| Original 14 | 256 | −.1301 / −.1236 | −.1313 / −.1258 | −.2222 / −.1950 | −.2303 / −.2062 |
| Transfer 32 | 256 | −.1064 / −.1023 | −.1039 / −.0999 | −.2649 / −.2326 | −.2711 / −.2441 |

At 256 both adaptive arms beat fixed on argument BPB in 31/32 transfer repositories and other BPT in 32/32, for each seed. Both improve both buckets in 14/14 original repositories. On transfer, sharing evidence was slightly better for argument BPB, while splitting by order was slightly better for other BPT at both ages.

**Limitation:** fixed .2 is the requested archived control, not a matched-strength comparator. The Bayesian arms start at .31 when active and can put substantially more mass on the copy candidate. Gains over .2 do not establish that adaptation beats a stronger prespecified static weight, or how much gain comes from adapting rather than copying more. Two undertrained scratch trajectories and two argument-bearing panels drawn from training-corpus repositories do not estimate official-model or production performance.
