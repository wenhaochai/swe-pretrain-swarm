# Does initial head/embedding alignment help raw argument prediction?

A local paired ablation of the *scaled* H2a S2 scratch setup in `/workspace/hydra-repotransfer46/run.py`, independent of histogram experiments. Both arms start with **untied** input embeddings and output head. The aligned initializer uses the same random matrix `z` for both (`embed = z/32`, `head = z/sqrt(32)`). In the shifted arm only, immediately after initialization and before constructing AdamW, copy `head.roll(+1, dims=0)` back into the existing parameter. Old row `i` goes to `(i+1) % 2048`, including special-token rows. There is no permutation of inputs, targets, tokenizer, optimizer indices, or output logits at evaluation. The head remains trainable in both arms; this is not weight tying, a frozen readout, or a shuffled vocabulary task.

## Design and checks

- Shared model and tokenizer loader from pinned reference code. Six layers, hidden width 32, vocabulary 2048, H2a source memory (4096 rows), sequence length 160, batch two, 1469 fit windows. AdamW (`foreach=False`, weight decay .01), LR .002 except projection `.002 * (.5/sqrt(160))`, global gradient norm clip 1. Same 256 sampled batches for the two arms within each seed; seeds 46211 and 46212. No new random permutation, schedule, tuning, or score adjustment.
- At construction, verify separate storage for embedding and head in both arms and the exact aligned initialization relation. Compare every named non-head parameter across the models for exact equality, including the embedding. Verify the inverse row roll recovers the entire reference head exactly and every same-index row changed. A row permutation is an orthogonal left multiplication: exact element and row multisets, Frobenius norm and mathematical singular values are unchanged. This intervention tests one specific deterministic misalignment, not the average over all permutations.
- Raw, causal next-token cross entropy: logits on `seq[:-1]` score `seq[1:]`. At 0/32/96/256 check for both arms that changing future lexical inputs (fixed shape and EOS boundaries on one fit window) leaves all tested prefix logits bitwise unchanged. Step 0 is descriptive only. Same 14 original and 32 transfer held-out training-corpus repos as the reference; 166 original repos excluded from transfer selection, 55 later eligible rows scanned. No transfer text in tokenizer fitting or optimization. Inherited loader checks repo disjointness; compare transfer membership digest in memory with archive. `/data/dev` guarded by the stage audit hook; zero forbidden events required. No official calls or publication.
- Primary: at 256, pooled **raw** argument BPB on transfer, shifted minus aligned (negative favors shift). Sum argument bits over repos and both seeds, divide by total literal argument bytes counting each seed's exposure. Not a mean of per-repo rates; the two seeds reuse the same repos, not 64 independent repos. Secondary: original panel, intermediate ages, and nonargument lexical bits per token (BPT, excludes EOS). Per seed, denominators are 7962 argument bytes / 3002 argument targets / 29702 other targets on transfer and 3924 / 1562 / 12746 on original.
- Controls are fresh same-process replays. Before retaining each aligned result at 32/96/256, compare both raw bit buckets for every repo on both panels to the pinned `46211-scaled.json` or `46212-scaled.json`. Archives have no step 0. The runner writes only anonymous panel-level bit sums, counts and provenance. No fitted objects, IDs, data snippets, or token arrays are saved.

## Reproduce locally

Use the existing workspace, original training corpus, installed CPU PyTorch environment, and pinned source files. The runner fails if its result path already exists. For a clean rerun use a new empty result directory. Each process trains both arms on its designated single CPU with one torch thread, no GPU, and a 1900-second timeout. CPUs 25/29 are not used. From a shell:

```sh
D=/workspace/hydra-headshift46
R=$(mktemp -d)
timeout 1900 taskset -c 34 python3 -IB "$D/run.py" "$R/46211.json" 46211 & p=$!
timeout 1900 taskset -c 35 python3 -IB "$D/run.py" "$R/46212.json" 46212 & q=$!
wait "$p" && wait "$q"
python3 -IB "$D/check.py" "$R"
```

`python3 -IB /workspace/hydra-headshift46/check.py` without an argument checks the supplied anonymous aggregates and prints both rates and paired deltas by seed and pooled. Floating-point rates are displayed rounded; the checker verifies the aligned bit sums with exact equality before rounding.

## Verified results

At 256 updates on the 32 transfer repos, rolling the head raised pooled raw argument BPB from **1.5361301 aligned to 1.5438376 shifted** (shift minus aligned **+0.0077076**; differences computed before rounding). Both seeds favored alignment, by different amounts: +0.0137891 (46211) and +0.0016260 (46212). On the original 14 repos the final direction reversed for both seeds: pooled 1.7469237 aligned versus 1.7416272 shifted, delta −0.0052966. Thus the large early benefit of alignment at 32 narrowed substantially, and its late argument advantage was panel-dependent. Other-token BPT still favored alignment on both panels at 256. These are paired observations on two seeds and fixed panels, not a significance test or an official evaluation.

All entries below are pooled *shift minus aligned*, in bits per argument byte or per other lexical token as labeled.

| Update | Transfer arg BPB | Transfer other BPT | Original arg BPB | Original other BPT |
|---:|---:|---:|---:|---:|
| 0 (descriptive) | +0.0223556 | +0.1161753 | +0.0262760 | +0.0940652 |
| 32 | +0.1026952 | +0.2655263 | +0.0897223 | +0.2321159 |
| 96 | +0.0053923 | +0.1379446 | −0.0040619 | +0.1238597 |
| 256 | +0.0077076 | +0.0662805 | −0.0052966 | +0.0685170 |

All 552 aligned per-repo bucket sums at nonzero ages replayed exactly (2 seeds × 3 ages × 46 repos × 2 buckets). Both processes exited successfully; measured runtime after imports was 1342 s / 1346 s, respectively. Full precision numerator totals are in `46211.json` and `46212.json`.
