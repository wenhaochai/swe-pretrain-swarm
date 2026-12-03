# Half-scale aligned head at initialization

At update 256, initializing the trainable head at half its normal aligned magnitude **reduced pooled raw argument BPB on the prespecified 32-repo transfer panel from 1.5361301 to 1.5156867** (half minus aligned −0.0204434). Both seeds improved (−0.0165965 and −0.0242903); summing the paired bit differences across seeds within each repo gave 24 wins, 0 ties and 8 losses for half. This is a contrast on two seeds and fixed panels, not a significance test or an official evaluation.

The secondary 14-repo original panel also improved at 256: 1.7469237 to 1.7343618 (−0.0125619; 9/0/5). The trajectory was not uniformly better. Transfer argument BPB differences at 0, 32 and 96 were −0.1998390, +0.1853609 and +0.1076710; the original panel followed the same sign pattern. Other-token BPT had mixed final results by seed: pooled differences −0.0019596 on transfer and −0.0144639 on original. Use the checker for all paired rates, both buckets' per-seed and across-seed W/T/L counts, and intermediate ages. Negative differences favor half.

## What changed, and what did not

Only `lm_head.weight` changed at initialization: in place, under `no_grad`, multiply the existing aligned head by exactly `0.5`, **once before AdamW is constructed**. The baseline initializer is `embed = z/32; head = z/sqrt(32)` with separate storage. Half therefore uses `head = 0.5 * z/sqrt(32)`, not a new width-dependent scaling rule. Token identity and input embeddings are unchanged. The head trains normally; no multiplier, temperature, prior, bias, or correction is applied to the raw readout during training or scoring.

The pinned headshift and repotransfer source supply the same model, loader, readout and scorer. H2a S2, six layers of width 32, 2048 tokens, 4096 memory rows, context 160, batch two; AdamW LR .002 (projection LR `.002 * .5/sqrt(160)`), weight decay .01, `foreach=False`, norm clip 1. Seeds 46211/46212 on CPU 34/35 respectively, one torch thread and the same seeded schedule of 256 batches over 1469 fit windows. No tuning or checkpoint selection. Only `/data/train/sessions.jsonl.gz` supplies corpus data. Tokenizer fitting and optimization exclude the original held-out repos; transfer selection occurs after tokenizer fitting, excludes all 166 original repos, and does not add fit windows. Transfer membership digest, window count, disjointness and the inherited dev-access guard were checked.

**Control provenance.** Only the half trajectories are fresh. For each seed at 32/96/256 the aligned result is the SHA-256-pinned `hydra-repotransfer46/<seed>-scaled.json` per-repo raw sums, verified in the previous headshift replay; their sums also match that replay's archived panel totals exactly. At update zero the aligned scores are the archived per-seed *panel totals* from `hydra-headshift46/<seed>.json` (`aligned` only), not inferred per-repo controls. No fresh aligned trajectory or fresh aligned panel scores. The fresh pre/post init diagnostic is not a control score: at 320 fit positions per seed all vocab logits after the edit were exactly half their pre-edit values and every argmax was identical. Every non-head parameter was exactly unchanged. The training loss and gradient norm were finite at every update; at each scored age changing future lexical inputs while preserving boundaries left prefix logits unchanged on the tested fit window. All stored bit sums are finite; both runs recorded zero dev events.

## Accounting and verification

`46211.json` and `46212.json` contain only anonymous half-arm repository bit sums and counts, plus provenance. Repo positions follow the pinned reference's sorted order within panel. The checker verifies each repo's literal argument bytes, argument targets and nonargument non-EOS lexical targets against the archives (original other counts from pinned `hydra-rescal46/result.json`). Per seed these totals are exactly **7962/3002/29702** for transfer and **3924/1562/12746** for original. Argument BPB divides summed raw argument bits by literal bytes, **not** argument targets. Other BPT divides other bits by other lexical targets. Pooled metrics sum both seeds' bits and double each panel denominator; they do not weight each repo equally. At 256, W/T/L uses strict comparisons on unrounded paired bit sums, with equal denominators within repo. Across-seed W/T/L sums the two paired differences for each repo before taking its sign, counting 32 or 14 repos, not 64 or 28. Update zero is descriptive only.

From outside the result directory, verify without training:

```sh
python -IB /workspace/hydra-headhalf46/check.py
```

For local reproduction with the same installed CPU environment and pinned workspace dependencies, use a **new** private directory. Neither command overwrites an existing result. The checker accepts a separate result directory and checks full-precision score fingerprints independently of runtime metadata.

```sh
D=/workspace/hydra-headhalf46
R=$(mktemp -d)
taskset -c 34 python -IB "$D/run.py" "$R/46211.json" 46211
taskset -c 35 python -IB "$D/run.py" "$R/46212.json" 46212
python -IB "$D/check.py" "$R"
```

Keep the anonymous sums local. No trained model, token sequence, repository identifier, data-derived lookup table, or example text was exported; no publication, archive, job submission, or git operation.
