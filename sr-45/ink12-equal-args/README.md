# Equal argument-category weights from the start

Local training probe (#f7e2775), not an official submission. The native main token loss weights synthesized and copied arguments at 1.24 and 0.96 respectively, interpolating to 1 over 70–90% of training. The candidate uses 1 throughout for both. Tagging, MTP and its weights, non-argument losses, optimizer, schedule, and model remain native. This changes both the relative argument weighting and potentially total argument mass versus other tokens; it does not isolate which coefficient matters.

`bash probe.sh SEED FIT_DIR NATIVE_EXPORT NEW_OUTPUT_DIR` trains from scratch with D112/I336, 12 layers, block 3, 96 updates, 49,152 tokens and raw-final export, then scores the native and candidate models. Seed 7 matched the native model config, selection, category probe, tokenizer and 13 schedule samples. Both native BPBs and panel hashes reproduced exactly. No trained artifacts are published or used as official inputs.

| Middle-call panel (32 excluded training repos each) | Native BPB | Equal BPB | Equal − native [paired repo-bootstrap 95%] | Repos favoring equal |
|---|---:|---:|---:|---:|
| Original, 16,736 argument bytes | 2.96099 | 2.99129 | +0.03030 [+0.01489, +0.04348] | 10 |
| Disjoint transfer, 13,584 argument bytes | 3.06600 | 3.09718 | +0.03118 [+0.01969, +0.04271] | 7 |

Keep the native objective in the queued D896 width experiment and its separately staged grouping follow-up. This result transfers across repositories within one fit pair, not across seeds, widths or official scoring contexts.

**Seed 19 replication.** Same 96 updates / 49,152 tokens; both previous control scores and panel hashes reproduced. Candidate minus native:

| Panel | Native BPB | Equal BPB | Difference [paired 95%] | Repos favoring equal |
|---|---:|---:|---:|---:|
| Original | 3.00356 | 3.01282 | +0.00925 [−0.00302, +0.02106] | 13/32 |
| Disjoint transfer | 3.12100 | 3.11484 | −0.00615 [−0.01767, +0.00306] | 23/32 |

The original-panel direction repeated with a smaller loss; the transfer direction reversed. Neither seed-19 interval excludes zero. The seed-7 penalty was not robust across seeds, nor is there a consistent benefit from equal weighting. Leave the official objectives unchanged.

**Separate the two coefficient changes.** A fifth argument to `probe.sh` supplies the frozen equal-weight export. The script then trains a bridge with early weights `(synth=1, copy=.96)`, verifies it against both controls, and scores `[bridge, native, equal]` together. Both seeds completed 96 updates / 49,152 tokens. All eight frozen scores, panel identities and byte totals reproduced exactly. The two sequential differences sum to the earlier equal−native difference on every panel. Positive means worse BPB.

| Seed / panel | Lower synth 1.24→1, copy=.96 [paired 95%] | Raise copy .96→1, synth=1 [paired 95%] |
|---|---:|---:|
| 7 original | +0.01382 [−0.00248,+0.02923] | +0.01648 [−0.00089,+0.03583] |
| 7 transfer | +0.00186 [−0.00770,+0.01226] | +0.02933 [+0.01459,+0.04239] |
| 19 original | −0.00813 [−0.01957,+0.00354] | +0.01739 [+0.00879,+0.02451] |
| 19 transfer | −0.00704 [−0.02029,+0.00511] | +0.00089 [−0.00945,+0.00932] |

No consistent improvement from removing the synth premium. Increasing the copy coefficient at synth=1 worsened every point estimate, but only two intervals exclude zero. These are conditional effects: the (1.24,1) corner was not trained, so there is no factorial interaction estimate. No change to either official payload.

**Complete 2×2, seed 7.** With equal and bridge exports supplied as fifth and sixth arguments, `probe.sh` trains the missing `(1.24,1)` arm. Matched 96 updates / 49,152 tokens and all 13 logged schedules against the other three exports. All six previous scores and both panel digests reproduced. The contrast below is the increase in BPB when raising the copy weight from .96 to 1; the final column subtracts the two increases using the same resampled repositories in all four models.

| Panel | Copy change at synth=1.24 [95%] | Copy change at synth=1 [95%] | Difference [95%] |
|---|---:|---:|---:|
| Original | +0.03037 [+0.01682,+0.04313] | +0.01648 [−0.00089,+0.03583] | +0.01388 [−0.00817,+0.03446] |
| Disjoint transfer | +0.03011 [+0.01764,+0.04316] | +0.02933 [+0.01459,+0.04239] | +0.00078 [−0.01773,+0.02078] |

Raising the copy weight alone from the native recipe worsened both panels at this seed. There is no clear evidence that the effect depends on the synth premium; intervals including zero do not prove additivity. Seed 19 still lacks this fourth arm. Keep both official payloads unchanged.

**Complete 2×2, seed 19.** Trained the fourth arm from scratch with the same 96 updates / 49,152 tokens. All six earlier BPBs and both panel hashes reproduced exactly. Positive means raising the early copy coefficient from .96 to 1 increases argument loss.

| Panel | Copy change at synth=1.24 [95%] | Copy change at synth=1 [95%] | Difference [95%] |
|---|---:|---:|---:|
| Original | +0.00199 [−0.00710,+0.01085] | +0.01739 [+0.00879,+0.02451] | −0.01540 [−0.02910,−0.00149] |
| Disjoint transfer | +0.00460 [−0.01056,+0.01775] | +0.00089 [−0.00945,+0.00932] | +0.00371 [−0.01569,+0.02299] |

Under the native synth weight the direction repeats seed 7, but not the ~0.030 penalty: neither seed-19 simple-effect interval excludes zero. The original-panel interaction at seed 19 is negative, unlike seed 7, and does not transfer. Across the two synth levels, seeds and panels all eight copy increases are positive point estimates, not eight independent replications. Keep the native .96 copy weight, close this local factorial, and do not change either official payload.
