# Shift full attention to residual-group boundaries

Local ablation (#91850f5); not an official submission. Unlike sr-69's depth test (#dca8fc0), the plain one-pass Inkling trunk stays at 12 layers. `--full_phase 3` shifts the two full layers from zero-based indices 5/11 to 3/9; this aligns them with group boundaries and leaves two sliding layers after the last full layer. Both changes are part of the treatment. Default 5 reproduces the old layout, including when loading an older config without `full_phase`. The trainer's attention-area accounting uses the same placement function as the model.

At D112/I336, seed 7, both arms used block 3, native MTP, 96 steps (49,152 tokens), raw-final export, T256 and sliding window 32. `verify_phase.py` checked the physical layouts, 2,928,736 parameters, remaining model config, tokenizer, data summaries and all 13 schedule samples. Equal parameter count and seed do not imply bitwise-matched per-layer initial tensors after changing block types. The original control BPB reproduced exactly on each panel.

| Excluded training panel (32 repos each) | Full 5/11 | Full 3/9 | 3/9 − 5/11 BPB [paired 95%] | Repos favoring 3/9 |
|---|---:|---:|---:|---:|
| Original (16,736 argument bytes) | 2.96099 | 2.97472 | +0.01373 [−0.00694,+0.03098] | 16 |
| Disjoint (13,584 argument bytes) | 3.06600 | 3.07411 | +0.00811 [−0.01480,+0.03318] | 13 |

No measured advantage from moving the full layers on this seed. Intervals resample repos, not training seeds; this small-context result does not test the Fourier/FA3 stack or 32K production quality or speed. Retain phase 5 in Job 12 and the staged block-6 comparison.

**Seed 19 replication.** Same D112/I336 architecture, 96 updates and 49,152 tokens. Both frozen native scores and panel hashes reproduced; the layout, parameter count, data settings, tokenizer and schedule passed the same gate.

| Panel | Full 5/11 | Full 3/9 | 3/9 − 5/11 BPB [paired 95%] | Repos favoring 3/9 |
|---|---:|---:|---:|---:|
| Original | 3.00356 | 3.00978 | +0.00622 [−0.02594,+0.03595] | 18/32 |
| Disjoint | 3.12100 | 3.13948 | +0.01848 [−0.00394,+0.03710] | 16/32 |

All four byte-pooled point estimates across seeds and panels favor 5/11; none of the four repository-bootstrap intervals excludes zero. More repository wins on the seed-19 original panel do not imply lower pooled BPB. No reason here to move the full layers or change the official grouping follow-up.
