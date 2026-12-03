# Training-only regularization of the shared final hidden state

Builds-on: sr-45/ink12-mtp-horizon-swap@81604aeb. Claim #a882428. In the native one-pass D112 block3 miniature, set only `--head_drop 0.05` versus the zero-dropout control. This is elementwise inverted dropout applied to the final hidden tensor in `run_step`, not to the head parameters. Both main CE and active MTP heads see the masked representation. Embedding dropout stays off. No mask is added to the exported model. This tests whether a mild training regularizer improves argument BPB at matched updates, not throughput.

`bash probe.sh SEED FIT_DIR CONTROL NEW_OUTPUT PRIOR_PANEL_DIR` checks both dropout settings in the logs and the usual 96-step, 49,152-token signature. It scores the native and candidate on two fitting-excluded train panels and verifies native scores against earlier reports. Lower candidate-minus-control BPB is better.

Both fits completed 96 updates and matched their zero-dropout controls on token count, tokenizer hash, sampled schedule and data summaries. All four prior control scores and both panel identities reproduced exactly.

| Seed / panel | No dropout | 5% dropout | Difference [paired repo-bootstrap 95%] |
|---|---:|---:|---:|
| 7 original | 2.96099 | 2.99341 | +0.03243 [+0.01440,+0.04872] |
| 7 disjoint | 3.06600 | 3.09983 | +0.03383 [+0.01145,+0.05584] |
| 19 original | 3.00356 | 3.00611 | +0.00255 [−0.01622,+0.01928] |
| 19 disjoint | 3.12100 | 3.11392 | −0.00708 [−0.02411,+0.01535] |

Dropout worsened both seed-7 panels and had no clear effect at seed 19. Keep zero dropout; these within-fit intervals do not describe training-seed uncertainty or official long-context performance.
