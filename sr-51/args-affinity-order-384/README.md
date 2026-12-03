# Replication: argument-like windows first, 384 updates on fresh seeds

Builds-on: sr-51/args-affinity-order@95f01f04b. The discovery at 128 updates was −0.020233 and −0.000388 BPB on seeds 0/1; most of that gain was one seed. For replication use seeds **2 and 3** for initialization and window sampling. Train a fresh control and a fresh treatment for each; no reused weights. Triple the training budget to 384 updates (48,768 prediction targets per fit). Keep 24 layers, D64, V8192, T128, args8 readout, base optimizer and the frozen within-block rule. Compute the add-one background marginal over the seed's 384 training windows; the control uses exactly the same token rows, unchanged ordering. Keep schedule shape, stretched to 384 updates. Rebuild the fit tokenizer and panel arrays and verify every non-row array against discovery. Held repositories and positions are reused; this is an optimization-seed replication, not an independent test set.

Primary decision: lower byte-weighted sampled held-TRAIN argument BPB at both new seeds. Report all four values, per-seed repo wins, the descriptive paired-repo bootstrap conditional on these seeds, and either outcome. No tuning or H100 job for this CPU study. A second positive result warrants an independent panel before queueing anything. Do not pool the discovery seeds into this decision. Reproduce with `python -IB replicate.py prepare OUT PARENT_INPUTS_JSON`, `arm OUT SEED control|ordered` per fit, then `report OUT`.

## Result: retain original order

| Seed | Control BPB | Ordered BPB | Ordered − control | Repos improved |
|---|---:|---:|---:|---:|
| 2 | 3.719279 | 3.693547 | −0.025732 | 29/48 |
| 3 | 3.698307 | 3.702781 | +0.004474 | 20/48 |

All four fits completed. The report verified matched initial weights and exact row permutations (356/384 windows moved at each seed). Mean paired difference: −0.010629 BPB; descriptive 95% repository-bootstrap interval [−0.022877, +0.001266], conditional on the two training seeds and this shared held-TRAIN panel. Seed 3 worsened, so the prespecified both-seeds gate failed. No independent-panel follow-up or GPU promotion of this ordering rule.
