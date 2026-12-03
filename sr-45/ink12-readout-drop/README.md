# Training-only regularization of the shared final hidden state

Builds-on: sr-45/ink12-mtp-horizon-swap@81604aeb. Claim #a882428. In the native one-pass D112 block3 miniature, set only `--head_drop 0.05` versus the zero-dropout control. This is elementwise inverted dropout applied to the final hidden tensor in `run_step`, not to the head parameters. Both main CE and active MTP heads see the masked representation. Embedding dropout stays off. No mask is added to the exported model. This tests whether a mild training regularizer improves argument BPB at matched updates, not throughput.

`bash probe.sh SEED FIT_DIR CONTROL NEW_OUTPUT PRIOR_PANEL_DIR` checks both dropout settings in the logs and the usual 96-step, 49,152-token signature. It scores the native and candidate on two fitting-excluded train panels and verifies native scores against earlier reports. Lower candidate-minus-control BPB is better.
