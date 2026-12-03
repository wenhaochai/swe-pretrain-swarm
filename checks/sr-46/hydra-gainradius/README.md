# Half final gain, full aligned head

## Result

At the primary endpoint (transfer32, pooled argument BPB, update 256), gain scored **1.7517858**, versus **1.5197311** for standard and **2.0008729** for half-head. Gain minus standard was **+0.2320547** (0/0/32 W/T/L); gain minus half-head was **−0.2490871** (32/0/0). Per-seed primary deltas versus standard were +0.2460853 and +0.2180241. Thus a trainable half gain did not recover standard performance by update 256, even though it beat the initially logit-identical half-head control.

Pooled results below are `gain − standard / gain − half-head`; lower is better. At every listed age and for both metrics, each repo favored standard over gain and gain over half-head, on both panels.

| Panel | Update | Argument BPB deltas | Other BPT deltas |
|---|---:|---:|---:|
| Transfer32 | 32 | +0.642280 / −0.032129 | +0.983947 / −0.050250 |
| Transfer32 | 96 | +0.515087 / −0.184777 | +1.382908 / −0.360430 |
| Transfer32 | 256 | +0.232055 / −0.249087 | +0.812432 / −0.715561 |
| Original14 | 32 | +0.618884 / −0.032216 | +0.975292 / −0.050300 |
| Original14 | 96 | +0.497470 / −0.178838 | +1.272723 / −0.352230 |
| Original14 | 256 | +0.239512 / −0.254375 | +0.715810 / −0.673617 |

Both gain runs finished and passed the checks below. Gain RMS rose from 0.5 to 0.96064 and 0.96125, respectively. Head radii remained within 3.0×10⁻⁷ of their initial radii in relative terms; the largest weight error against the direct FP64 update was below 6.15×10⁻⁶ of the realized step. These are two matched local scratch seeds, not evidence about longer training or production behavior.

## What ran

One new arm, two scratch fits: seeds 46211 and 46212, CPUs 27 and 28 respectively, one thread each. Before constructing either optimizer state, set the existing trainable 32-element final RMS norm gain with `m.norm.fill_(.5)`. No forward scale or freezing. The separately stored aligned FP32 head remains full size (`z/sqrt(32)`, embedding `z/32`). Standard (full head, unit initial gain) and half-head (half head, unit initial gain) are **historical**, not new fits: the checker pins `hydra-headradius46/check.py` and both AdamH result JSONs by SHA-256 and runs its verification-only entry point. The older all-AdamW archives are not the trained controls in any contrast here.

Both optimizers, the loss, batch schedule, scorer and data setup match the pinned head-radius runner. One head shard uses the actual eager `_adamh_sharded_part1` and `_adamh_sharded_part2` from `inkling2-hydra-preflightfix46/optim_zero1.py`, zero FP32 moments, betas .9/.98, ε=1e−20, constant relative LR .02, head-only clip at 1. All remaining parameters (including final gain) use scratch AdamW after a separate clip at 1, LR .002 except memory projection `.002*.5/sqrt(160)`, betas .9/.999, ε=1e−8, decay .01, `foreach=False`. No width scaling, warmup, cooldown, distributed run or BF16 copy. Each seed uses its archived `256 × 2` window schedule, checked by digest; 160 positions/window, 1469 fit windows, six layers, width 32, H2a S2, 4096 memory rows, 2048 vocabulary. The corpus is `/data/train/sessions.jsonl.gz`. The 14 original scoring repos are excluded from training; the transfer panel selects 32 other repos after tokenizer fitting, excluding all 166 original repos. No dev calls, tuning, or checkpoint selection.

## What was checked

- Rebuild the seeded, unmodified model as an **initialization oracle only**. Compare every named parameter, apply the gain intervention, and verify that only the gain differs; the full head equals the aligned initialization element-for-element. Halve only the oracle's head, with unit gain. Check every FP32 logit's bit pattern on the 320-position fit probe **and** all scored positions in both panels against this half-head model. Its logits are reconstructed, not retrieved from a saved checkpoint. Independently match both buckets' age-zero per-repository target-bit sums to the archived half-head results, the fixed-probe logit RMS to the archived half-head RMS and the initial head radius to the archived standard radius.
- Check every real AdamH update against direct double-precision vector arithmetic from the pre-step raw gradient, head and moments. Check both moments and the entire retracted head; weight error is relative to realized step length. Track worst error and worst relative Frobenius-radius drift over all updates, not just at scoring ages. At ages 0/32/96/256, check exact prefix-logit invariance under the baseline's future-input perturbation, score both panels, and record gain RMS, head radius and full-vocabulary logit RMS on the same fit probe. Archived controls lack trained gain RMS; it is not imputed.
- Per-seed JSONs store anonymous per-repo bit sums and counts, in the same verified panel order as the archives. Argument BPB divides by literal argument bytes, other BPT by nonargument non-EOS target count. Per seed: transfer = 7,962 bytes / 3,002 argument targets / 29,702 other targets; original = 3,924 / 1,562 / 12,746. Pools sum across seeds and use twice the denominator, not an unweighted average over repos. W/T/L compares gain to each control using unrounded bit totals **within the same repo**, summing the two seeds before comparing for pooled W/T/L. Negative deltas favor gain.

## Reproduce locally

With the existing pinned `/workspace` dependencies, check saved numbers and print every metric by seed and pooled. This mode does not load corpus data or fit models:

```sh
D=/workspace/hydra-gainradius46
python -IB "$D/check.py"
```

To reproduce only the new arm, use a new private directory (outputs are exclusive-create). The final command compares and checks the new aggregates; elapsed times need not agree:

```sh
R=$(mktemp -d)
taskset -c 27 python -IB "$D/check.py" "$R/46211.json" 46211 && \
taskset -c 28 python -IB "$D/check.py" "$R/46212.json" 46212 && \
python -IB "$D/check.py" "$R"
```
