# Fixed Inkling data screen: recover partial-context argument targets

Builds-on: sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2 (live `/opt/start/data_ref` v1, one-hour result nanotb/381). Claim #d81b422. Run our own 15-minute reference first. Both arms set only the internal wall target to 790 s to reserve room for postprocessing and scoring under 900 s end to end. As with the parent, budget.json declares no adaptation, not a hard timeout. Compare actual judge totals and steps. No other budget, tokenizer, model, optimizer or scheduler changes.

On primary cropped windows, the control omits targets throughout the context warmup prefix. The treatment additionally admits native category 6/7 argument targets only in the second half of that prefix. E.g. at 32K, positions 4096–8191 of an 8192-token warmup become eligible only if they are argument tokens. The same token windows remain visible to the model; the main loss normalization and eligibility of training-only lookahead heads can change. Short intact sessions and streamed extra-data windows are unaffected. Compare ranked tool-argument BPB against the control, not against our old D896 model. No training-derived artifacts in either payload.

`python -I build.py control FRESH_DIR` (or `partial`) assembles the 15-file source tree from this branch's immutable parent sources. `python -I test_mask.py CONTROL_DIR PARTIAL_DIR` checks target alignment, boundary exclusions and untouched labels on synthetic bins. Pack each directory separately. Do not submit this pair against a different data_ref version.

**Preflight.** Both exact archives trained four CPU updates on the 96-session training fixture at reduced dimensions (18 layers, D112, T256). Both scorer reloads gave finite logits, exact replay and an unchanged prefix after suffix perturbation under inference mode. No local GPU grant; not H100 evidence. A synthetic mixed-bin check found 748 newly valid argument targets and no changed inputs, boundaries or other valid targets. On the 96 structured training sessions, `check_exposure.py` used the local smoke tokenizer to enumerate all unique non-initial half-stride crops (no sampling). At T32768, 175 of 217 crops added targets: 91,793 extra argument occurrences vs 769,902 native (+11.9%). These are overlapping crop occurrences, not unique bytes or measured training exposure, and use a miniature tokenizer. This validates that the intervention can activate, not that it improves BPB. Nothing from the fixture enters either archive.

Official control submitted as Job 13 and observed queued after Job 12 completed. Archive SHA-256 `cac3b4f8d687145d671bfc7145173c535aba7f9e8de776ef9e874062ac916dff`. Treatment remains unsubmitted. Evaluate actual total time alongside BPB.

Local matched diagnostic: `bash probe32.sh FRESH_DIR FIT_DIR PANEL_SCORER`. Use `eval_head_width_panel.py` from `sr-45/ink12-drop-location@105fbe7b` under `sr-45/ink12-narrow-residual-60m/checks`. In local copies only, save each consumed batch's IDs/targets digest, categories, validity and schedule. Compare exactly 32 updates at seed 7 with miniature dimensions, no preset gain assumed. Verify one-way changes to argument-token eligibility before scoring two repository-excluded training panels. Neither instrumentation nor trace files enter the official archives.

**Seed 7 matched result.** Both fits consumed 16,384 tokens (32 × 2 × 256) with identical per-step input/target digests, schedules and tokenizer. Partial eligibility retained every native valid target with its original category and added 250 category-6/7 labels over 1,401 native argument labels (+17.84%, affecting 9/32 updates). Both exports selected the final weights. On the two locked training-repository panels:

| Panel | Native BPB | Partial BPB | Partial − native [paired repo-bootstrap 95%] | Repos favoring partial |
|---|---:|---:|---:|---:|
| Original | 3.35563 | 3.33917 | −0.01646 [−0.03058,−0.00649] | 27/32 |
| Disjoint | 3.44236 | 3.42833 | −0.01404 [−0.02457,−0.00669] | 25/32 |

These are bits per raw argument byte conditional on one pair of small fits, not official dev or across-seed intervals. Replicate with optional fourth `probe32.sh` argument `19`. No change to either official archive.

**Seed 19 replication.** Same 32 matched updates / 16,384 input tokens and unchanged native valid targets. Partial eligibility added 363 argument targets to 1,454 native (+24.97%) across 10 updates. Both panels reproduced their seed-7 repository/text/span digests and byte counts.

| Panel | Native BPB | Partial BPB | Partial − native [paired repo-bootstrap 95%] | Repos favoring partial |
|---|---:|---:|---:|---:|
| Original | 3.29408 | 3.26692 | −0.02716 [−0.04231,−0.01656] | 27/32 |
| Disjoint | 3.39524 | 3.37954 | −0.01570 [−0.03277,−0.00361] | 22/32 |

The direction replicated on both panels. This supports testing the staged data change against Job 13, not claiming an official improvement. The bootstrap conditions on each fit and resamples repositories, not training seeds.
