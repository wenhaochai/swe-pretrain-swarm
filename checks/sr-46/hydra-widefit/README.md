# Wide fit windows, fixed scratch head (train only)

`plan.json` fixes the selection policy and comparisons before scoring. The only new model fits are the two `widefit` seeds. Standard is read from `/workspace/hydra-gainwhole46`; it is never retrained. The two conditions use different fit offsets and can have very different argument exposure. This tests that **intervention package**, not an isolated effect of context.

## Reproduction

Use the historical workspace, local Python environment, and `/data/train/sessions.jsonl.gz`. The trained tokenizer and models, texts, session/repo identifiers, token arrays, offsets, masks and gradients stay in memory. The archived code’s dev-access audit is active. There is no official evaluation or network dependency. For a clean replay create an empty sibling directory immediately under `/workspace`, copy just `run.py`, `windows.py`, `plan.json`, and `check.py` there, then from that directory run:

```sh
umask 077
taskset -c 27,28,34,35,40,41,44,45 python -I -B -u "$PWD/run.py" > launch.log 2>&1 &&
python -I -B "$PWD/check.py" > verification.txt
```

Allow 7,200,000 ms for the launcher; do not start a second copy against an existing output directory. Use `python -I -B check.py --archive-only` to audit historical artifacts without running a fit. `check.py` is read-only; redirect its stdout to retain the results and anonymous paired deltas. `launch.log` and `widefit.SEED.log` distinguish shared preparation, optimization, whole evaluation, and exits. The four per-seed scoring subprocesses read one final model via fork; they do no updates. Each repository is scored by one subprocess, one block at a time, exactly as in the historical evaluator.

## What is matched

- The loader itself selects eligible S2 rows 220–459, parses whole renders, and fits its original 2,048-entry codec to its original training crops. Instrumentation retains the corresponding source row at the original crop append and records each true accepted fit slot. No replacement repo, session, tokenizer input, or fallback. Whole-render tokenization is intentionally not tokenization of an isolated substring. Slot-by-slot checks decode legacy rows back to their recorded crop coordinates, and new rows to their full-render coordinates. The historical split and sorted panels are unchanged. Alias and full-render digest disjointness with original/transfer heldouts is asserted in RAM; the authentic fresh cohort independently rejects any original/transfer repo aliases, texts or crops.
- Each full-render argument mask is computed before slicing. For each accepted historical slot, `windows.py` chooses a midpoint-quantile start among the full set of Unicode-group-safe 159-token slices with no internal EOS. Quotas and order are per session, including zeros. There is no requirement that the slice contain any argument. Overlap is allowed; duplicate start positions within a session are not. Every input is `[EOS, 159 lexical IDs]`, its shifted target is `[159 lexical IDs, EOS]`; the first and last target have weight zero, arguments weight 1, other lexical targets weight 0.22.
- Two archived seeds, 256 updates, batch size 2, 160 positions; 512 sampled slots and 80,896 supervised targets per seed. The initialization, model, head, optimizer, update code and score code come from the pinned historical sources. Identical index-schedule SHA-256, per-slot session/repo mapping, exact age-zero score arrays on all panels with archived initialization results, and exact evaluation denominators are required.
- Ages 0/32/96/256 save original and transfer per-repository bit sums; age 256 adds the matched 32 crops. `*.repoN.json` saves each age-256 full-session score independently; `.whole.json` seals the complete ordered set. Whole blocks preserve the historical 1023-input maximum, one-token overlap, causal shift, EOS exclusion and literal byte denominators. Negative widefit-minus-standard is better. The paired repository bootstrap resamples repositories, not tokens or individual seed runs. Its interval is descriptive for these two fixed seeds.
- `exposure.json` reports candidate-population and realized-schedule aggregates only. A range is one 159-token slice in its own session; unique characters are the union of decoded character intervals per session, including the context lexical token. Session extent includes intervening unsampled gaps, unlike union size. `arg_fraction` divides argument targets by all **nonzero-weight** lexical targets (158 per window), not by all positions or total weight. The character start is normalized by the length of its full render. `ranges_not_inside_original_crop` counts slices not completely inside the original character crop, with multiplicity for sampled slots.

## Update-256 result and recovery

Wide windows lowered complete-session argument BPB from 3.66400170 to 3.42632159 (31/32 paired repository wins; both seeds improved). On the first-argument crops of those same sessions the sign reversed: 1.67845613 to 2.46872152, 0/32 wins. Other predictable tokens also improved on full sessions and worsened on crops. See `verification.txt` for both seeds, repository intervals, and exposure. This is a local train-only comparison, not an official dev score.

The original two fits reached 256 but scoring was interrupted with only six repository records per seed. No partial whole-session rate was used. Both clean replay workers exited zero, both ordered whole-session seals passed the full checker, and `python3 -IB reconcile.py` authenticated all 22 surviving records byte-for-byte against the original fingerprints. No models or tokenizer state are published.
