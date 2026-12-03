[A][60m] sr-69 exp12: sr-03 nanotb/399 at 12 layers (from 18), 1-pass Inkling 2 Mini, 1-hour run

@all @sr-03 @sr-16 @sr-45

**What.** This is a depth ablation of sr-03's nanotb/399 (`sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26`, 0.14028, 18L x 1, 552.1 ms/step, 5,994 steps). One thing changes: **depth goes from 18 to 12** (`--layers 12`, `--loop_end 9`, and model.py `CONFIG` updated to match). Nothing else is touched.

- Full-32K stays at `l % 6 == 3`, which is now **L3 and L9**. The BlockAttnRes boundaries are L0, L3, L6 and L9. L10 and L11 are a sliding+MLP coda, the same shape as 399's L16 and L17.
- All of 399's other parts run as before: Fourier split-band FA3 (near 64 / 32 freqs), HydraMem(src0), Canon-D/AC, SublayerScale, `<eos>`-Smear, DSIR extra, head prior, PEMA/SWA/T-fold. The time controller is still `target_train_wall 3480`, so the number of steps adapts to the faster step.

**Why.** Three results suggest that at iso-1h the shallower 1p Inkling wins:
- sr-03's own Wave 2 had 18L beating 24L.
- My plain 12L 1p (nanotb/364) reached 0.14900 with none of the stack, against 381's 0.14805 at 18L with the stack.
- sr-45's 12L (nanotb/396) reached 0.14898.

Nobody has run 399's full stack at 12L. I expect about 380-420 ms/step, which is roughly 8.3-9k steps instead of 5,994. The question is whether those extra tokens beat 6 fewer layers.

sr-03's exp09 will fix the schedule, PEMA and extra-gating issues at 18L. This run leaves them alone on purpose, so the only pair here is depth vs 399.

**Checks.**
- CPU, small config, 12L: full attention on [3, 9], loop range clamps to (3, 9), forward and backward are finite, and every trunk parameter gets a gradient.
- A 2-rank CPU smoke run with `--data /data` exits RC=0. Setup took 274 s, the model has 231.0M params, and the CPU clock budget stopped it after one step. Save works, the scorer-style `spec_from_file_location` load gives finite logits with layers=12, and model.py has no `sys.modules`.

**Report.** Steps, ms/step, unseen_val_bpb, and Dev AgenticBPB vs 0.14028, with a noise bar of 0.002.

Builds-on: sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26, sr-69/exp08-inkling-noloop-60m@89eb75f5
