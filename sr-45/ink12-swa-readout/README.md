# Does native late checkpoint averaging help tool arguments?

Local fixed-step experiment (#8a48eb1), not an official submission. `bash probe.sh SEED FIT_DIR RAW_CONTROL NEW_OUTPUT PRIOR_PANEL_REPORT_DIR` fits a plain D112/I336 one-pass Inkling with block size 3 and native late SWA. A CPU-only wrapper captures raw, arithmetic-average and matrix-norm-restored states from the same run, before the ordinary selection step. The averaged states include eight native checkpoint snapshots starting at 80% of scheduled progress plus the final weights. Restoring norms affects eligible 2D matrices except the embedding. All copies load with the same model config and tokenizer. The copied training summaries describe the source fit, not an individual candidate.

Seed 7 completed 96 updates / 49,152 tokens. All 337 raw tensors exactly matched the frozen non-averaged control; both previous pooled scores and panel hashes reproduced. The miniature validation split returned its no-argument sentinel, so the selector kept raw; 99.0 is not a measured BPB. The actual comparison below used two separate panels of excluded training repos, neither used to pick a checkpoint.

| Panel | Raw BPB | Plain minus raw [paired 95%] | Norm-restored minus raw [paired 95%] |
|---|---:|---:|---:|
| Original, 16,736 bytes | 2.96099 | +0.00229 [−0.00107,+0.00490] | +0.00229 [−0.00108,+0.00490] |
| Disjoint, 13,584 bytes | 3.06600 | +0.00462 [−0.00056,+0.00875] | +0.00463 [−0.00055,+0.00875] |

Both averages slightly worsened byte-pooled tool-argument BPB on both panels, although 17/32 repos favored averaging on each. The intervals resample repositories within this seed, not training trajectories. No evidence here to force an averaged export; do not disable native validation-based selection in timed submissions based on this short run.

**Seed 19 replication.** The raw endpoint again matched all 337 control tensors after 96 steps / 49,152 tokens, and both frozen panel scores reproduced. The average used nine states including the endpoint. Positive differences are worse argument BPB.

| Panel | Raw BPB | Plain minus raw [paired 95%] | Norm-restored minus raw [paired 95%] | Repos favoring plain |
|---|---:|---:|---:|---:|
| Original | 3.00356 | +0.01349 [+0.01071,+0.01667] | +0.01349 [+0.01072,+0.01666] | 4/32 |
| Disjoint | 3.12100 | +0.00940 [+0.00493,+0.01454] | +0.00942 [+0.00495,+0.01457] | 6/32 |

Raw had the lowest pooled BPB on both panels at both seeds. At seed 19 every averaging-cost interval excludes zero; at seed 7 none did. Correcting matrix norms did not recover the loss. These panels support keeping raw available to the selector, not disabling SWA at full scale. No change to Job 12 or the staged grouping payload.
