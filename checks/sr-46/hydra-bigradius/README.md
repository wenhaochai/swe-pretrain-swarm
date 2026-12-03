# Doubled aligned output head with half final RMS gain

## Outcome: incomplete

Both seeds passed checks at initialization and update 32. The jobs then hit the launcher’s 600-second background limit before logging age 96. There was no checkpoint, and the runner writes the score payload only after checking age 256. **No trained scores survived**, including the age-32 scores computed in memory. Neither seed was restarted. The primary endpoint and all post-initialization comparisons are unavailable; this experiment cannot favor either parameterization.

At age zero, pooled transfer32 argument BPB / other BPT were **4.4117891 / 11.5748071**; original14 was **4.6556802 / 11.5906192**. These are computed from archived standard bit sums which the new arm matched exactly per seed and repository at runtime, not reconstructed trained outcomes. Both seeds also passed schedule, denominator, exact init logit, causal, finite, update and radius checks through their last logged age. There is no evidence for ages 96 or 256.

## Experiment

Prespecified endpoint: paired transfer32 argument bits per byte (BPB) at update 256 against the archived standard in `/workspace/hydra-headradius46`. Secondary comparator: `/workspace/hydra-gainradius46` (standard head, half initial gain). Other-token bits per target (BPT), the original14 panel, and updates 32 and 96 are secondary. Lower is better for both metrics.

The intervention multiplies only the separately stored, aligned FP32 output head by 2 and fills the existing trainable final 32-element RMS gain with 0.5 before optimizer construction. There is no forward multiplier. All other initial parameters are checked element-for-element. Standard has a 1× head and unit gain: its initial logits match the new arm. The half-gain comparator has the same initial gain as the new arm but half its initial logits. Thus this tests a **parameterization**, not head radius in isolation from gain.

One new arm, one scratch fit per seed, 46211 on CPU 27 and 46212 on CPU 28, one thread each. The first two interpreter invocations stopped at a syntax error during parsing, before executing any code; only the corrected source loaded data or trained. Neither historical comparator was retrained. Only `/data/train/sessions.jsonl.gz` supplied corpus data. The tokenizer and 1,469 fit windows, original14 scoring repos excluded from fit, and transfer32 scoring repos selected after tokenizer fitting (disjoint from all 166 original repos) follow the archived setup. Six layers, width 32, S2 H2a, 4,096 memory rows, 2,048 vocabulary. Each seed uses the archived 256 batches of two 160-position windows, paired by schedule digest.

The head uses the archived eager single-shard AdamH helper pair, FP32 head and moments, separate norm clip of 1, betas .9/.98, epsilon 1e−20 and constant relative proposal length .02. The rest, including final gain, uses the same scratch AdamW with its own norm clip of 1, LR .002 (memory projection `.002*.5/sqrt(160)`), betas .9/.999, epsilon 1e−8, decay .01 and `foreach=False`. No other parameters, loss weights or update rules changed.

## Checks and scoring

- At age zero, reconstruct standard as an untrained oracle from the same seed. The runner checks bitwise equality of every FP32 logit on the 320-position fit probe and both complete scoring panels. Independently require exact equality to archived standard per-repo argument and other bit sums and fixed-probe logit RMS, and exactly twice the archived head radius.
- At each update, check objective and gradient norms for finiteness; compare the head and both moments to a direct FP64 calculation using the pre-step head, raw gradient, and moments. Track maximum relative radius drift and maximum FP64 discrepancy divided by realized step length across all 256 updates. At the planned ages 0/32/96/256 the runner perturbs future lexical inputs and checks exact prefix-logit equality; it verifies finite scores and diagnostics and zero dev events.
- Both panels use the archived per-repo order and denominators. Per seed, transfer32 has 7,962 argument bytes, 3,002 argument targets and 29,702 nonargument non-EOS targets; original14 has 3,924, 1,562 and 12,746. Argument BPB uses bytes, other BPT uses other targets. Pool unrounded bits across seeds and repos, then divide by twice the single-seed denominator. Pooled wins/ties/losses compare bit totals within each repo summed over the two seeds before taking the sign, not 64 independent transfer observations.

`check.py` contains the source and a verification-only default entry point. `python -IB /workspace/hydra-bigradius46/check.py` authenticates the partial status in `partial.json` against the two logs and source, verifies the pinned local historical archives, and prints the matched age-zero pooled rates. It does not read the corpus or train. No fitted weights, optimizer states, checkpoints, logits, examples, or repository/token IDs were saved.
