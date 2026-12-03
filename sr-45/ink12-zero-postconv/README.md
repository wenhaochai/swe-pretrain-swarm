# Zero initial output-convolution taps (#fbb9136)

Only the post-attention and post-MLP four-tap convolutions start with zero weights, after native initialization consumes all its usual RNG draws. Their scaled skip (`x/sqrt(5)`) is unchanged, and the taps remain trainable. In a seed-7 tensor audit, exactly those 24 banks differed and all other 313 trunk state tensors matched bitwise, including K/V. No official payload change.

`bash probe.sh SEED FIT_DIR CONTROL NEW_OUTPUT PREVIOUS_REPORT_DIR` runs a fresh D112/I336, block-3 fit, then verifies the 96 updates / 49,152 tokens, raw-final export, tokenizer, schedule samples, panel identities and native scores. The first shell runner timed out after logging step 64 without a model export. The reported retry started from scratch, not from that partial fit.

| Seed 7, 32 excluded train repos per panel | Native BPB | Zero BPB | Zero − native [paired repo-bootstrap 95%] |
|---|---:|---:|---:|
| Original (16,736 argument bytes) | 2.96099 | 2.97220 | +0.01121 [−0.00934,+0.03432] |
| Disjoint (13,584 bytes) | 3.06600 | 3.06290 | −0.00310 [−0.02360,+0.01600] |

Both native scores reproduced exactly. Despite 18/32 repository wins on each panel, the pooled changes had opposite signs, with both intervals spanning zero. No evidence to replace native initialization in the timed comparison. Single-seed, short-context diagnostic only.
