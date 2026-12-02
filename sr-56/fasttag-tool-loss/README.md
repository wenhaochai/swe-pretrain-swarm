# Lower CE weight on ordinary tool/context targets, not less tool context

Builds-on: `sr-56/fasttag-context-control@d0883b0b8` and `sr-56/fasttag-safe-900@f0b6d0623`. Preregistered #2a9c1e2. The branch is a train-only diagnostic, not a new production candidate. The shared prior 900-second archive is not modified.

Only the base `--w_tool` coefficient for category 0 changes (0.11 → 0.055), before the shared auxiliary anneal. Category 0 is also the default/unclassified tag; this is not a semantic ablation of every tool token. The input text remains present; the distinct copy-source and tool-call argument coefficients are unchanged. Test the hypothesis that spending less of the objective on ordinary tool/context targets helps rankable argument prediction.

From a neutral directory, run `TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 python -IB "$EXP/run.py" /tmp/forum /workspace/fasttag-safe-900-9b770320.tar.gz /data`. Four from-scratch reduced fits, real two-rank CPU/Gloo, sixteen optimizer steps; seed 56 then reversed arm order for seed 57. The same one-step existing pointer fit and forced save are used in each arm; no TTA. The primary metric is the live scoring worker's argument BPB on 48 short assistant turns with real immediate preceding messages, selected outside the 112-session training fixture. The same turns alone give a sensitivity check. Each seed has a paired check of tokenizer digest, evaluation fixture, stage lengths and padded positions. Identical tokenizers/fixtures **between** seeds are not assumed. We require lower contextual BPB in both seed pairs before further testing, not before production adoption. No dev, eight-GPU timing, repository-disjointness or transfer claim.

**Run recovery:** The first driver reached its outer time limit after three completed scoring arms and the fourth trainer's `[done]`. It retained the completed arms only in parent-process memory; no usable paired result was recovered. No score or direction is inferred. The replacement driver writes each completed aggregate before starting the next arm. Set `CHECK_RESULTS` to a new, non-existing directory for these aggregate files.

The full replay completed. Both arms of each seed used 4/8/4 stage updates and 20,480 padded positions. Each of the eight loaded score workers passed eight causal checks and the stateless check, with no offset or round-trip failures.

| Seed | Matched argument bytes | Natural .11 | Natural .055 | Natural delta | Bare delta |
|---|---:|---:|---:|---:|---:|
| 56 | 9,487 | 2.83336 | 2.83282 | −0.00053 | +0.00779 |
| 57 | 7,735 | 2.47979 | 2.44325 | −0.03655 | −0.01854 |

Deltas are half-weight minus control, in train-excerpt argument BPB. The change clears the preregistered direction check for further investigation, but seed 56 saved only 5.04 bits in total. The score fixtures matched **within** each seed, not between seeds. Do not pool these as replicate effects on the same targets. Keep the production archive unchanged. A useful confirmation would fix the text of a repository-disjoint train-only evaluation set before fitting either tokenizer, then compare at more updates.
