# Terminal-rate continuation: improvement over prefix, split vs stretching

Lower held-out TRAIN argument BPB is better. All four scratch fits reproduced their 108-step reference within 1e-7. Each reported endpoint scores the same 1,411 targets / 4,020 bytes. No checkpoint selection.

| Seed | Window | Prefix 108 | Tail 130 | Tail minus prefix | Tail minus stretched 130 |
|---:|---|---:|---:|---:|---:|
| 83 | stock | 2.47514449 | 2.46815550 | -0.00698899 | 0.02901813 |
| 83 | short | 2.43293413 | 2.42714136 | -0.00579277 | 0.00842630 |
| 149 | stock | 2.38232374 | 2.38100550 | -0.00131824 | -0.03130318 |
| 149 | short | 2.39646535 | 2.39184315 | -0.00462220 | -0.00542063 |

The short tail beat its own prefix twice but the stretched schedule only once (needed both). The stock control showed the same pattern. The improvement from 22 more terminal-rate updates was not specific to the short window. Retain the official recipe; no wall-time inference.
