# Does the half-head result transfer to a norm-preserving head optimizer?

## Matched experiment

Both arms train from scratch. They start with the same embedding `z/32` and a separately stored, aligned, trainable output head `z/sqrt(32)`. Half multiplies **only** that head by 0.5 once, before optimization. The checker tests every non-head parameter for equality, and tests exact halving of every vocabulary logit on the same 320 fit positions at initialization. There is no forward scale, bias, post-hoc calibration, or tied storage. Both arms use the exact pinned `hydra-headhalf46` setup and scorer: 6 layers × width 32, S2 H2a with 4096 memory rows, 2048 vocabulary, 1469 fit windows, 256 paired batches of two 160-token windows. Seeds 46211/46212 use CPU 27/28 respectively, one CPU thread per process. Only `/data/train/sessions.jsonl.gz` supplies corpus data. The original 14 repositories are excluded from fit; the 32 transfer repositories are selected after tokenizer fitting, excluding all 166 original repositories. No dev evaluation, tuning, or checkpoint selection.

**Optimizer boundary.** Only `lm_head.weight` goes through the actual eager `_adamh_sharded_part1` and `_adamh_sharded_part2` imported from `/workspace/inkling2-hydra-preflightfix46/optim_zero1.py` (SHA-256 `ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a`). One shard is the entire head: the three FP64 scalar sums from part 1 feed part 2 directly. As in production, the raw head gradient gets a separate coefficient `min(1, 1/max(||g_head||,1e-12))`, before moments. The class defaults supply β₁=.9, β₂=.98, ε=1e−20, max norm=1. Zero FP32 moments, fixed betas with `1−βᵗ` bias corrections, no head decay. The head rate is **constant .02**: the base coefficient in production `train.py`'s `peak_lr = 0.02 * base_scale`, explicitly without its width scaling, warmup, or cooldown. It is a relative proposal length, not a per-element AdamW learning rate. The scratch forward uses the updated FP32 head, not a quantized BF16 copy. No distributed optimizer, fused CE, Muon trunk, or production schedule was tested.

The other parameters retain scratch AdamW (LR .002; memory projection `.002*.5/sqrt(160)`; betas .9/.999, ε=1e−8, decay .01, `foreach=False`). They share a norm clip of 1 **excluding the head**, so the head and remaining parameters cannot attenuate each other's gradients at clipping. The archived all-AdamW experiment instead clipped all parameters together. The comparison transfers a head update *and its clipping boundary*; it does not isolate retraction alone.

**Independent numerical check.** On every real update, a separate double-precision calculation starts from the pre-step head, moments and raw gradient, computes clipped-gradient EMAs explicitly, bias-corrects them to obtain `u`, forms `v = W − .02 ||W|| u/||u||`, and returns `||W|| v/||v||`. This direct vector norm does not use the helpers' inner-product expansion. We compare both moment tensors and the entire new head, not just its radius. Per-seed aggregates record worst errors to date (weight error divided by actual step length), worst relative radius drift over *all* updates, and head clipping counts. `step_abs` is the latest realized chord length, `step_rel` divides it by the pre-step radius, and `relative_from_init` is displacement from initialization divided by its radius. At initialization all three are zero because no step has occurred.

## Scoring and reproduction

Argument BPB divides raw argument bits by literal argument bytes; other BPT divides nonargument, non-EOS lexical bits by the corresponding target count. Per seed, transfer has 7962 argument bytes / 3002 argument targets / 29702 other targets; original has 3924 / 1562 / 12746. Pooled rates use both seeds' bit sums and twice the one-seed denominator. W/T/L for half uses strict comparisons on unrounded paired bit sums; pooled W/T/L sums the two differences within each repo before taking its sign. The checker prints both arms, deltas and W/T/L for each seed and pooled, for both buckets at every age. Update zero matches the pinned AdamW references exactly (full panel totals from `hydra-headshift46`; half per-repo sums from `hydra-headhalf46`). Later AdamW contrasts use pinned full per-repo sums from `hydra-repotransfer46` and half from `hydra-headhalf46` as historical comparators, **not** replay assertions.

Run `python -IB /workspace/hydra-headradius46/check.py` to verify anonymous aggregates without reading corpus data or training. For a fresh local reproduction use an empty private directory and the pinned workspace dependencies:

```sh
D=/workspace/hydra-headradius46
R=$(mktemp -d)
taskset -c 27 python -IB "$D/check.py" "$R/46211.json" 46211
taskset -c 28 python -IB "$D/check.py" "$R/46212.json" 46212
python -IB "$D/check.py" "$R"
```

Outputs contain only anonymous bit sums, counts, aggregate diagnostics and provenance; no model, tokens, examples or repository identities.

## Outcome

At update 256 on the 32 transfer repos the standard-radius arm scored 1.5197311 argument BPB and the half-radius arm 2.0008729 (+0.4811418). Each seed lost on all 32 repositories in both buckets. The +1.5279922 other BPT penalty and original-panel (+0.4938863 argument BPB) results also favor standard radius. Thus the half-weight improvement under scratch AdamW at 256 (−0.0204434) did not transfer to this production-head-update comparison. This is not a full production schedule or an official score. Retain the standard head radius. The half-gain placement from the separate parity test retains the full radius while matching the initial half-head logits; its trained outcome remains unknown. See `report.txt` for both seeds, all ages, diagnostics and denominators.
