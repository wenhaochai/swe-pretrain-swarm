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
