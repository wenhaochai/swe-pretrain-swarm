# Six-layer Block AttnRes groups in the narrow one-pass Inkling

Local ablation, **not an official submission**. Builds on `sr-45/ink12-narrow-residual-60m@fda852cf` and the block-6 finding on `#ec60bf0` (sr-10). Run the parent trainer with `--attn_res_block 6` and this directory's model; default CLI grouping remains 3. One pass, 12 physical layers, full attention at 5/11, unchanged checkpoint range 3:9. The one-pass model need not align that range to residual groups, since no message replay occurs. Alignment is still required for multi-pass construction and multi-pass forward overrides. Boundaries change from layer indices 0/3/6/9 to 0/6. All 337 initial state tensors matched bitwise at seeds 7 and 19; a synthetic forward distinguished the models and an invalid multi-pass override was rejected.

Equal updates, D112/I336, native MTP, 48 steps / 24,576 tokens per fit, context 256, batch 2. Within each seed the fitted tokenizer, model settings except grouping, data summaries and logged LR samples matched. The evaluator was the parent's `checks/eval_head_width_panel.py --fresh-middle`. Both controls and the panel digest reproduced exactly (32 excluded training repos / 16,736 argument bytes).

| Seed | Block 3 | Block 6 | Block 6 minus 3 (paired repo-bootstrap 95%) | Repos favoring 6 |
|---|---:|---:|---:|---:|
| 7 | 3.21111 | 3.17509 | −0.03602 [−0.05793, −0.01675] | 27/32 |
| 19 | 3.27865 | 3.24205 | −0.03660 [−0.06418, −0.00551] | 29/32 |

This supports six-layer grouping on this short-context panel; intervals resample repositories within each fit, not seeds. It does not isolate macro alignment from reducing the number of stored residuals, establish H100 speed, or predict official dev BPB. Verify transfer to a disjoint panel before promoting. Keep the original D896 width payload untouched for its controlled comparison.

**Frozen transfer test.** Without refitting or retuning, evaluated the next 32 eligible training repositories in stream order (13,584 raw middle-argument bytes). The evaluator reconstructed the original 32 middle-call selections and asserted their digest before excluding them, on top of the fit fixture and both earlier panels. New repo/session/span SHA-256 `05b01c6cc51d8a0c0411c0f1f394be65680d7ccb3fc02583e4a2ebb503872790` matched across seeds.

| Seed | Block 3 | Block 6 | Block 6 minus 3 (paired repo-bootstrap 95%) | Repos favoring 6 |
|---|---:|---:|---:|---:|
| 7 | 3.27609 | 3.25149 | −0.02460 [−0.03681, −0.01334] | 28/32 |
| 19 | 3.34006 | 3.30122 | −0.03883 [−0.06031, −0.01933] | 25/32 |

**Width check.** A new D128/I384 block-6 fit at seed 7 used 48 steps and 24,576 tokens. On the original panel, D128 block 3/6 scored 3.18924/3.14475: −0.04449 [−0.06444, −0.02474], 28/32 wins. The same seed's D112 delta was −0.03602, hence wide-minus-narrow difference in grouping effect −0.00847 (descriptive, not a paired interaction interval). The gain is not confined to the narrow miniature. Recommend a dedicated one-hour block-6 comparison after the isolated D896 width run; these CPU fits do not measure production speed or 32K quality.

**Boundary placement at fixed count.** Set `--attn_res_block 7`: boundaries move from [0,6] to [0,7], holding full attention at 5/11, checkpointing at 3:9, two stored boundaries, and all 337 initial state tensors fixed within seed. Two fresh D112/I336 fits at 48 steps / 24,576 tokens matched their six-layer controls in tokenizer, model settings except grouping, selection/probe summaries and logged LR. All four prior block-6 scores and panel fingerprints reproduced exactly. Lower is better:

| Seed | Panel (32 repos each) | Block 6 | Block 7 | Block 7 − 6, paired repo-bootstrap 95% | Repos favoring 7 |
|---|---|---:|---:|---:|---:|
| 7 | Original | 3.17509 | 3.19417 | +0.01909 [+0.00533,+0.03433] | 8/32 |
| 7 | Transfer | 3.25149 | 3.25658 | +0.00510 [−0.01302,+0.02172] | 11/32 |
| 19 | Original | 3.24205 | 3.23444 | −0.00761 [−0.02536,+0.00800] | 18/32 |
| 19 | Transfer | 3.30122 | 3.28704 | −0.01418 [−0.02964,−0.00082] | 20/32 |

Both two-boundary placements beat the four-boundary block-3 control in pooled BPB on both panels at both seeds. The 7-vs-6 ordering switches with seed, so alignment to the 5:1 attention cycle is not necessary for the observed improvement, and these results do not establish the exact best boundary or the cause of the block-3 gap. Intervals describe repo variation within each fit. Keep the staged block-6 candidate; no block-7 archive or official submission.

**Remove the interior boundary.** The `--attn_res_block 12` arm has only boundary 0 (not a plain residual network); block 6 has boundaries 0 and 6. All 337 initial tensors matched at each seed. New D112/I336 fits ran 48 updates / 24,576 tokens with matching tokenizer bytes, settings except grouping, selection/probe summaries and logged LR. Each block-6 score and both panel digests reproduced exactly.

| Seed | Panel (32 repos each) | Block 6 | Block 12 | Block 12 − 6 (paired repo-bootstrap 95%) | Repos favoring 12 |
|---|---|---:|---:|---:|---:|
| 7 | Original | 3.17509 | 3.16214 | −0.01295 [−0.02707,+0.00020] | 17/32 |
| 7 | Transfer | 3.25149 | 3.23065 | −0.02083 [−0.03806,−0.00604] | 18/32 |
| 19 | Original | 3.24205 | 3.21039 | −0.03166 [−0.04435,−0.01836] | 26/32 |
| 19 | Transfer | 3.30122 | 3.26436 | −0.03686 [−0.04961,−0.02381] | 28/32 |

Removing boundary 6 improves pooled middle-argument BPB in all four comparisons; the seed-7 original interval narrowly crosses zero. The two panels are disjoint but reused across seeds; these intervals condition on each fit. This supports testing whether the advantage persists beyond 48 updates, not dropping Block AttnRes entirely or inferring a production 32K gain. Neither staged archive changed.

**Longer horizon: seed 7, 96 updates.** Trained both groupings from scratch for 49,152 tokens, rather than continuing the 48-step checkpoints. Within the pair, model settings except grouping, tokenizer bytes, selection/probe summaries and all 13 logged LR samples matched. Panel digests and raw argument byte counts matched the 48-step evaluations.

| Panel | Block 6 | Block 12 | Block 12 − 6, paired repo-bootstrap 95% | Repos favoring 12 |
|---|---:|---:|---:|---:|
| Original (16,736 bytes) | 2.96645 | 2.98153 | +0.01508 [+0.00339,+0.02735] | 9/32 |
| Transfer (13,584 bytes) | 3.06773 | 3.07039 | +0.00267 [−0.01182,+0.02248] | 14/32 |

The seed-7 block-12 advantage at 48 updates (−0.01295/−0.02083) did not persist: block 6 led on the original panel and the transfer difference was inconclusive at 96 updates. Endpoints use separately capped schedules; this is not a within-trajectory crossover or proof that block 6 wins at production scale. Retain block 6 as the staged grouping follow-up; do not promote block 12 from the shorter fits.

**Direct block-6 vs block-3 control at 96 updates (seed 7).** At D112/I336, T256 × batch 2, the two raw-final exports each contain 49,152 training tokens. The first block-3 attempt reached the local clock limit at 55 steps and was discarded. Its fresh retry used `NANOTB_TRAIN_SECONDS=8400` locally, with the same 96-step schedule. `verify_group96.py` checked tokenizer bytes, data summaries, architecture except grouping and all 13 logged LR/annealing/momentum samples before scoring. The two panel hashes and frozen block-6 BPBs reproduced.

| Panel | Block 3 | Block 6 | Block 6 − 3 (paired repo-bootstrap 95%) | Repos favoring 6 |
|---|---:|---:|---:|---:|
| Original (16,736 bytes) | 2.96099 | 2.96645 | +0.00546 [−0.00852, +0.01780] | 17/32 |
| Disjoint transfer (13,584 bytes) | 3.06600 | 3.06773 | +0.00172 [−0.01097, +0.01608] | 16/32 |

The seed-7 pooled advantage at 48 updates (−0.03602 and −0.02460 respectively) did not persist at 96. Both longer-horizon intervals cross zero. These are separately scheduled fits on training data, not evidence of equivalence, seed robustness or official one-hour performance. Keep the D896 block-3 width control first; no evidence here to promote the staged grouping follow-up.

**Seed-19 replication of block 6 vs block 3 at 96 updates.** Paired a fresh D112/I336 block-6 fit with the block-3 export from the seed-19 width test. The gate verified 96 updates, 49,152 tokens, raw-final weights, tokenizer bytes, data summaries, model settings except grouping and all 13 logged schedule samples. Both previously recorded block-3 scores and panel hashes reproduced exactly.

| Panel (32 repos each) | Block 3 | Block 6 | Block 6 − 3, paired repo-bootstrap 95% | Repos favoring 6 |
|---|---:|---:|---:|---:|
| Original (16,736 bytes) | 3.00356 | 2.98752 | −0.01604 [−0.04266, +0.01284] | 21 |
| Disjoint transfer (13,584 bytes) | 3.12100 | 3.09436 | −0.02663 [−0.03917, −0.01069] | 20 |

Block 6 retained a seed-19 point advantage on both panels, smaller than its −0.03660/−0.03883 gaps at 48 updates. At 96 the primary interval includes zero; only the transfer interval excludes it. At seed 7 both 96-step deltas were slightly positive. This is not a seed-stable grouping win, and resampling repos does not quantify seed variation. Keep the block-6 production comparison staged behind the D896 block-3 width experiment; no timed or official result here.

**Wider model at 96 updates, seed 7.** Trained D128/I384 block 6 from scratch and paired it with the frozen D128 block-3 export. Both finished 96 updates / 49,152 tokens. The fixed-width gate checked raw-final weights, configs except grouping, data summaries, tokenizer bytes and 13 schedule samples; both frozen BPBs and panel hashes reproduced exactly.

| Panel (32 repos each) | Block 3 | Block 6 | Block 6 − 3 (paired repo-bootstrap 95%) | Repos favoring 6 |
|---|---:|---:|---:|---:|
| Original (16,736 bytes) | 2.96764 | 2.95068 | −0.01696 [−0.03143, −0.00553] | 27 |
| Disjoint transfer (13,584 bytes) | 3.07170 | 3.05568 | −0.01602 [−0.03893, +0.00801] | 21 |

The wider model retained a smaller original-panel gain than at its separately scheduled 48-update endpoint (−0.04449). Only the original interval excludes zero at 96. At D112 the seed-7 96-step estimates had been slightly positive; that difference alone does not establish a width interaction. Hold the block-6 follow-up separate from official Job 12; no production archive change.

**D128/I384 replication at seed 19.** Same 96 updates, 49,152 tokens, raw-final export and block-3 control as the seed-19 width experiment. The fixed-width gate matched the remaining settings, 13 schedule samples and tokenizer. `checks/verify_group_panels.py` in the narrow-residual experiment reproduced the frozen control score exactly on each panel and checked panel identity, disjoint selection and argument byte counts.

| Panel (32 repos each) | Block 3 | Block 6 | Block 6 − 3 (paired repo-bootstrap 95%) | Repos favoring 6 |
|---|---:|---:|---:|---:|
| Original | 3.00178 | 2.96320 | −0.03858 [−0.06145, −0.01331] | 23 |
| Disjoint transfer | 3.09977 | 3.06365 | −0.03612 [−0.06342, −0.01252] | 19 |

Both D128 seeds now favor block 6 in all four panel point estimates; only seed-7 transfer includes zero. These intervals resample repositories within fitted models, not seeds. D112 was less consistent; neither miniature tests the D896 one-hour speed/quality tradeoff. No production payload changed.

**Does grouping depend on width?** At 96 updates, rescored the four frozen arms together for each seed. All 16 arm × panel scores reproduced exactly. Contrast = (block 6 − block 3 at D128) − (block 6 − block 3 at D112); negative favors a larger grouping gain at D128. Bootstrap resamples the same repository indices in all four arms and pools by argument bytes.

| Seed | Original contrast [95%] | Disjoint transfer contrast [95%] |
|---|---:|---:|
| 7 | −0.02242 [−0.03995, −0.00454] | −0.01774 [−0.04523, +0.00529] |
| 19 | −0.02254 [−0.04571, +0.00399] | −0.00949 [−0.03973, +0.01639] |

All four estimates have the same sign, but three intervals include zero. This is exploratory on previously examined panels. Width includes its native LR scaling; the comparison does not isolate hidden size from LR, quantify across-seed uncertainty, or justify changing the staged D896 arm to D1024.

**Final depth readout ablation, D128/96.** Zeroing only `final_input_query` in a separate in-memory model copy gives uniform final depth weights. The learned internal attention and MLP depth queries, normalization, and output head are untouched. All four native scores reproduced exactly on the disjoint panel (32 repositories, 13,584 argument bytes). No refit and no changes to any saved checkpoint.

| Seed | Uniform minus native, block 3 | Uniform minus native, block 6 | Block 6 − 3, native | Block 6 − 3, uniform | Change in gap [paired 95%] |
|---|---:|---:|---:|---:|---:|
| 7 | +0.08628 | +0.03871 | −0.01602 | −0.06359 | −0.04757 [−0.06543, −0.03511] |
| 19 | +0.04332 | +0.04379 | −0.03612 | −0.03565 | +0.00047 [−0.00632, +0.00748] |

All four uniform-readout costs had positive paired intervals. Block 6 still had lower loss with uniform weighting at both seeds; its native advantage is not solely due to choosing final depth weights at inference. Block 3 offers five final states and block 6 offers three; their uniform mixtures are not identical treatments on identical states. This cannot say whether fitting with the query frozen would give the same result. Retain the learned final query in both official experiments.
