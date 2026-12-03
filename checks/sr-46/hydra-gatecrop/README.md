# Does the historical gate comparison survive a change of repositories at fixed crop policy?

Three cells, one fixed comparison at update 256. Negative gate minus cap80 favors the gate. Argument rates are bits per **literal argument byte**; other rates are bits per **predictable non-argument, non-EOS target**. Both are ratios of sums. The two seeds share evaluation repos, not 64 independent draws. The old repositories and new repositories are distinct; only the two fresh scopes are paired by repository. This is a deterministic train-corpus diagnostic, not an official evaluation.

## Result at update 256

**The historical pooled argument advantage reverses on the fresh repositories even under the same crop rule.** For seed 46212 the fresh-crop gap is small and the gate wins 19/32 repos despite losing on the pooled byte denominator. Across seeds the gate wins exactly half of repos on fresh-crop arguments; the paired repo-bootstrap interval for its pooled gap straddles zero. Moving from fresh crops to fresh whole sessions shifts the argument gap further toward cap80 for both seeds. On other tokens cap80 wins all six pooled cells; changing scope narrows its advantage for one seed and widens it for the other.

| Seed | New crop bucket | Raw | cap80 | Gate | Gate − cap80 | Repo W/T/L |
|---:|---|---:|---:|---:|---:|---:|
| 46211 | Arg BPB | 1.71358510 | 0.96275418 | 0.96963368 | +0.00687950 | 14/0/18 |
| 46212 | Arg BPB | 1.69871652 | 0.96103603 | 0.96169313 | +0.00065710 | 19/0/13 |
| 46211 | Other BPT | 5.28090554 | 3.60321109 | 3.62895877 | +0.02574768 | 6/0/26 |
| 46212 | Other BPT | 4.96627835 | 3.52210701 | 3.53032051 | +0.00821349 | 14/0/18 |

The path below is computed on unrounded archived losses; display is rounded. Each cell is gate minus cap80. Step 1 changes panel; step 2 changes scoring scope on the **same** fresh repos.

| Seed | Bucket | Old crop | Step 1 | Fresh crop | Step 2 | Fresh whole | End − start |
|---:|---|---:|---:|---:|---:|---:|---:|
| 46211 | Arg BPB | −0.00454344 | +0.01142295 | +0.00687950 | +0.01061605 | +0.01749556 | +0.02203900 |
| 46212 | Arg BPB | −0.01194323 | +0.01260033 | +0.00065710 | +0.01440524 | +0.01506234 | +0.02700557 |
| 46211 | Other BPT | +0.02791546 | −0.00216778 | +0.02574768 | −0.01310618 | +0.01264150 | −0.01527396 |
| 46212 | Other BPT | +0.01220116 | −0.00398767 | +0.00821349 | +0.00214505 | +0.01035854 | −0.00184262 |

Mean-seed fresh-crop argument gap **+0.00376830** (W/T/L 16/0/16; paired-repo 95% bootstrap [−0.00155273, +0.00879465]). Mean-seed fresh whole-minus-crop change **+0.01251065** ([+0.00749793, +0.01753327]). For other tokens, the same estimates are **+0.01698059** (10/0/22; [+0.00912437, +0.02515940]) and **−0.00548057** ([−0.01515349, +0.00405504]). `verification.txt` gives the path, raw/cap80/gate, repo W/T/L, and repo bootstrap by seed; all numbers can be regenerated from the JSON records.

Both pinned workers reached `complete` without restart. The outer background wrapper was stopped by its time limit while workers were still scoring; both original worker processes continued under their own 20-minute limits and wrote complete records. The checker verified 768 exact requested old-panel control sums, including all 384 at update 256, and the SHA-256 pins of both old and both fresh-whole reference JSONs (printed in `verification.txt`). The archived whole-session report also reproduced byte-for-byte via its aggregate checker, and the old dense gate oracle passed 2,064 synthetic rows. No whole-session model forwards were repeated.

## Design and exact crop

The fresh selector is the actual hash-pinned `/workspace/hydra-gatefresh-resume46/panel.py`, called unmodified, yielding the same texts in acceptance order. Eligible indices count rows of at least 1,024 Python characters. In `[3000,6000)`, it examined 118 rows, skipping 85 historical alias matches and one within-panel duplicate. The accepted complete renders have 32 distinct texts, 64 normalized aliases, and zero observed alias/text overlap with diagnostic fit/eval, long eval, S2, S3, prior transfer, and the old gate panel (694 historical aliases, 1,188 distinct whole/cropped historical text hashes). This checks observed aliases and exact text, not unseen renames, shared templates, or fuzzy overlap. Each selected complete text's argument bytes were verified against the corresponding pinned whole-session record before any new scoring. No replacements, repo-name sorting, loss-based exclusions, token subsampling, or changes to the codec.

1. Parse assistant spans, then complete tool calls inside those spans, then nonempty argument spans `[a,b)` **on the complete render**. Use the actual `hydra-conflictconfirm46/run.py` crop statement: `lo=max(0,first_arg_start-256)`, `hi=min(len(text),lo+20480)`. These are **characters**, not bytes or tokens. Encode `text[lo:hi]` separately; translate retained spans to `(a-lo,min(b,hi)-lo)` for `a<hi`. Do not reparse a substring that may lack its assistant header or closing tag.
2. Execute the actual held-out loop from `ablate_stage5_hydra46.py`. Its incremental decode offsets group pieces that jointly emit Unicode characters. A nonempty token belongs to the span containing its **last character**. Try non-overlapping lexical-token windows starting at `0,1023,2046,…`; `stop=min(start+1023,len(ids))`. Clear the first mask bit (context only); reject a cut through a grouped character at either seam, absence of shifted argument targets, or a first target sharing the context token's character. Keep the **first qualifying** window, which need not in principle be the first window or full width. Record failure rather than selecting another repo.
3. Score the retained IDs plus one appended model EOS, no extra BOS. A prediction at input `j` is counted using target `j+1` and its mask. EOS is in neither bucket. For bytes, use `[off[start,1],off[stop-1,1])` in the character crop, **excluding the context-only first token**, intersect each translated argument span, then count literal UTF-8 bytes of the intersections. This is not the total length of the pieces assigned to argument targets. JSON `crops` records the actual half-open text and token coordinates anonymously; `byte_span_char_*` are full-text **character** coordinates delimiting the byte-count domain.

`audit.py` checks every pack's shifted mask, IDs, EOS and clipped literal bytes independently against the full text's assistant ∩ call ∩ argument character coverage. `offset_check.py` independently refits only the historical codec, replays selection without a model, compares decoded offsets with the codec's UTF-8 piece offsets, and counts what would change if one incorrectly reparsed the character crop. Corpus reads are from `/data/train/sessions.jsonl.gz`; no dev data, git, official scoring entry point or network requests.

**Observed crop audit:** All 32 qualified on the first candidate (`start=0, stop=1023` lexical tokens in the separately encoded crop). Full-text character starts ranged from 9,812 to 11,718; 31 of 32 character crops ended before the complete text ended. There were zero differences between the two offset methods across 260,461 character-crop token rows, and zero historical-versus-full-span mask or literal-byte mismatches. In contrast, reparsing the already-cut character crop would change **319 target flags across 6 repos**. That is a counterfactual parsing error, not an error in the historical readout. All 32 fresh-crop/whole repo pairs remain matched.

| Single-seed evaluation population | Repos | Literal argument bytes | Arg targets | Other non-EOS targets |
|---|---:|---:|---:|---:|
| Old crop | 32 | 7,456 | 2,791 | 29,913 |
| Fresh crop | 32 | 7,819 | 3,095 | 29,609 |
| Fresh whole | 32 | 602,528 | 280,989 | 2,129,465 |

Fresh-crop denominators are 1.298% of fresh-whole literal argument bytes and 1.390% of fresh-whole other targets. Those percentages compare counts, not losses. Fresh whole has 2,410,486 lexical tokens in 2,371 blocks; fresh crop has one window per repo.

## Models, readouts and interpretation

One unbranched scratch run each: seed 46211 / CPU 25 and seed 46212 / CPU 29, `python -IB`, single-threaded, CPU-only. Reuse pinned S2 fit-only codec (2,048 vocabulary), 6-layer width-32 H2a, 1,469 training windows, context 160, batch 2, scaled-projection AdamW and identical minibatch schedule for 256 updates. Same-model old-crop controls at 96 and 256; only age 256 is scored on new crops. No training on fresh rows; no gate fitting, parameter sweep or checkpoint selection. Historical four-arm control routine is replayed as-is; tilt is incidental to that equality test, not a new-panel arm. New crop scorer is the same three-arm kernel as fresh whole, with one block per repo.

Fixed `raw=p`; causal suffix histograms of orders 1,2,4,8 smooth and cap to yield `cap80=A*p+B`, `sum(B)=1-A<=0.8`. Gate uses `g=1-max(p)` over the unmodified full-vocabulary float64 softmax; `q=(1-g*(1-A))*p+g*B`. Raw/cap80 retain the pinned target cross-entropy arithmetic; gate checks positive and normalized full-vocabulary rows. No label-dependent gate. All arms see the same crop forwards. Historical whole records are **read**, not rescored: complete renders were blocked at 1,023 inputs with a one-token seam overlap and resets. Cropping can change tokenization, neural context, histogram state, boundary positions, and relative repo/bucket weights. **Do not subtract crop bit sums from whole bit sums to infer a remainder.**

The path uses differences between measured pooled *gate minus cap80* rates. First change repos at fixed crop rule; then change coverage and conditioning on fixed fresh repos. This is a descriptive telescoping identity, not two identified causal effects. It neither estimates the missing old-whole cell nor assumes an absence of interaction. W/T/L compares unrounded paired bit sums, lower wins. For a mean-seed estimate, average within repo before pooling. For uncertainty, resample fresh repos (both arms, both seeds, both scopes travel together), 50,000 draws, RNG 46601. Percentiles describe sensitivity to repository composition for these two fixed seeds; tokens and seeds are not independent samples.

## Reproduction

Read-only verification of aggregates: `python -IB /workspace/hydra-gatecrop46/check.py`. Independent data-only check: `taskset -c 28 python -IB /workspace/hydra-gatecrop46/offset_check.py`. The prior full-session job is never launched. For a deliberate replay, copy `run.py` and `audit.py` into a new empty output directory on the same mounted environment. For each `(seed,cpu)` above, run `timeout 20m taskset -c "$cpu" python -IB "$NEW/run.py" "$NEW/$seed.json" "$seed"`. Existing outputs are refused. No model, weights, per-token traces, repo names, or session texts are archived.
