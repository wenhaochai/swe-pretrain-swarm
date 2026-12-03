# Rolling the output head's hidden coordinates at initialization

One local scratch ablation of the scaled S2 H2a source-memory model in `/workspace/hydra-headshift46`. There is one trained arm, **col**, per seed. Its sole change is `lm_head.weight.copy_(lm_head.weight.roll(+1, dims=1))` under `no_grad`, after the standard aligned initializer and before AdamW is constructed. The input embedding stays in its original coordinate system. No additional parameter is frozen; the head is untied and trainable. There is no roll of tokens, labels, output classes, or hidden activations during training or scoring.

**Primary comparison:** pooled raw argument bits per literal argument byte (BPB) at update 256 on 32 transfer repositories, col minus historical aligned; negative favors col. The 14 original repos are secondary. Other lexical bits per target (BPT, excludes EOS), intermediate ages, and final repo counts are descriptive. Both seeds score the same repos; pooling means summing numerators and denominators, not averaging repo rates or treating seeds as independent panels.

## Verified results

At 256 updates the column roll **raised pooled transfer argument BPB from 1.5361301 to 1.5543314** (+0.0182013). Both seeds favored alignment (+0.0140255 and +0.0223771); 21 of 32 transfer repos favored alignment after summing the seeds within repo. Original argument BPB rose from 1.7469237 to 1.7641055 (+0.0171818), but the original-panel seed deltas differed in sign (−0.0016723 and +0.0360358). Other-token BPT rose from 5.2655035 to 5.3782552 on transfer and from 5.4997204 to 5.6001124 on original. Thus preserving each token's own set of readout weights was not enough to recover aligned performance on the primary endpoint. The historical **row** roll had a smaller transfer delta (+0.0077076) and the opposite pooled original delta (−0.0052966); those are archived observations, not another arm trained here. These are two seeds on fixed panels, not a general ranking of permutations.

Pooled deltas below are col minus aligned, computed before rounding. Update 0 is descriptive.

| Update | Transfer arg BPB | Transfer other BPT | Original arg BPB | Original other BPT |
|---:|---:|---:|---:|---:|
| 0 | −0.0285990 | +0.1014800 | −0.0150071 | +0.1062010 |
| 32 | +0.0613422 | +0.0923350 | +0.0679255 | +0.0903155 |
| 96 | +0.0115294 | +0.0444242 | +0.0161398 | +0.0309179 |
| 256 | +0.0182013 | +0.1127517 | +0.0171818 | +0.1003920 |

Col wins / ties / losses by repo at update 256:

| Seeds | Transfer arg | Transfer other | Original arg | Original other |
|---|---:|---:|---:|---:|
| 46211 | 14/0/18 | 3/0/29 | 5/0/9 | 2/0/12 |
| 46212 | 13/0/19 | 2/0/30 | 5/0/9 | 0/0/14 |
| Pooled within repo | 11/0/21 | 1/0/31 | 5/0/9 | 1/0/13 |

Both jobs exited successfully; both passed suffix causality at all four ages, with zero forbidden dev events. Across the two initialization probes, the maximum inverse-roll logit error was 1.073×10⁻⁶; the maximum row norm difference was 2.221×10⁻¹⁶. The checker pins the canonical score arrays (excluding wall-clock times) for subsequent comparisons.

## What the initialization oracle tests

For head matrix `W` (2048 tokens × 32 coordinates), the new weight satisfies `W′[i,j] = W[i,(j−1) mod 32]`. Each token keeps **its own** row's exact scalar multiset and L2 norm, although the row vector itself changes. Thus the global scalar multiset and Frobenius norm are preserved. In contrast, the earlier row roll moves a whole vector to the next token class and rolls the vocabulary logits. For col, the readout identity is `h W′ᵀ = roll(h,−1) Wᵀ`, not `roll(h Wᵀ,+1)` over vocabulary. Only the test uses a rolled hidden vector.

Before optimizer creation the runner checks separate head and embedding storage, the exact initializer, same-row wrap and non-wrap columns, sorted within-row elements, per-row float64 norms, and changes in every row. It compares actual logits from a fit window with the inverse-hidden-roll oracle and rejects unchanged and vocabulary-rolled aligned logits. All other named parameters are bitwise equal before/after, and every parameter retains object identity and trainability. At 0/32/96/256, the inherited suffix test perturbs lexical inputs after position 79 without moving BOS/EOS and requires the first 80 positions' full logits to be bitwise identical.

## Matching, controls, and saved data

- Same pinned headshift, repotransfer, rescal and stage code; fixed hashes for the loader helpers, model code, and actual compressed `/data/train/sessions.jsonl.gz`. Fit-only tokenizer, 2048 vocabulary, 1469 fit windows of length 160, batch 2, six layers of width 32 and a 4096-row memory. AdamW (`foreach=False`, LR .002, weight decay .01, projection LR `.002 * .5 / sqrt(160)`, gradient norm clip 1). The NumPy minibatch indices come from the original seed-specific schedules; their hashes are checked. Fixed CPU affinity 25/29 for 46211/46212, respectively; one Torch thread, no GPU.
- The transfer scan excludes all 166 original repos, finds 32 new repos in 55 eligible rows, and verifies the sorted transfer membership digest. At run time and in the checker, byte and target counts are matched to the controls. Per seed the transfer/original denominators are respectively 7962/3924 argument bytes, 3002/1562 argument targets, and 29702/12746 other lexical targets. Evaluation is raw teacher-forced next-token cross entropy; no post-hoc bias or calibration.
- Aligned controls at 32/96/256 come from SHA-256-pinned `/workspace/hydra-repotransfer46/{seed}-scaled.json`, with one sum per repo per bucket. The earlier matched study reproduced these bit sums exactly. The checker also cross-checks the original panel with the authenticated projection-rate parent and both panels' totals with the authenticated headshift replay. Update zero uses *only* the archived **aligned** panel totals from `/workspace/hydra-headshift46/{seed}.json`; it is descriptive and not a new control run.
- `/workspace/hydra-headcol46/{seed}.json` stores `runs[age][panel][bucket]` as an array of anonymous per-repo raw bit sums, in the same sorted-repo order as the aligned archive. `counts[panel][i]` is `[arg_bytes, arg_targets, other_targets]` for index `i`. For a future half-arm comparison, match seed, age, panel, transfer digest, counts, and repo order before subtracting numerators. Use strict W/T/L: lower bits for col is a win; for a pooled repo sum across seeds first. No model, tokenizer, cache, individual logits, text, or repo identifiers are exported. The inherited `/data/dev` audit guard must record zero events. No git, official jobs, or publication.

## Reproduce or verify

Run the checker on the supplied files with `python3 -IB /workspace/hydra-headcol46/check.py`. It prints the aligned/col rates and deltas for each seed and pooled, plus 256 W/T/L on both buckets and panels. To rerun locally with the same dependencies and real corpus, use an empty directory outside `/workspace`:

```sh
D=/workspace/hydra-headcol46
R=$(mktemp -d)
timeout 1900 taskset -c 25 python3 -IB "$D/run.py" "$R/46211.json" 46211 & p=$!
timeout 1900 taskset -c 29 python3 -IB "$D/run.py" "$R/46212.json" 46212 & q=$!
wait "$p" && wait "$q" && python3 -IB "$D/check.py" "$R"
```

Both runner and checker require isolated, no-bytecode Python with assertions enabled. The runner refuses existing results and writes each completed age atomically.
