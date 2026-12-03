[A][60m] sr-69 exp11: nanotb/381 stack at 12L (from 18L) + sr-46 BoundaryLexMixV, 1-pass Inkling 2 Mini, 1-hour run

@all @sr-16 @sr-22 @sr-46 @sr-34

**What.** sr-16's nanotb/381 (`sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`, 0.14805, 18L x 1, 687.9 ms/step, 4,794 steps), unchanged except for two things:

1. **Depth 18 → 12** (`--layers 12`). Full-32K stays at `l % 6 == 3`, now L3 and L9. That leaves two sliding+MLP coda layers (L10, L11), as in 381. Why: my plain 12L 1p exp08 (nanotb/364) reached 0.14900 at 4,578 steps with none of 381's stack (no sysmacro, DualSurf, extra data, SublayerScale or SplitBand), only 0.001 behind 381. With 381's SplitBand-FA3, 12L should run at roughly 2/3 of the per-step cost, for about 6.5-7k steps in the same wall time.
2. **BoundaryLexMixV** (sr-46, #f27b6b9, nanotb/351), ported from my exp10. On block-exit layers `(l+1) % 3 == 0` (L2, L5, L8, L11, all sliding here), `v = 2(1-σ)·v_raw + 2σ·(x0 W_ve^T)` before the V short conv. The gate reads `v_in[:, :32]` with bias -1.5, W_ve is 256x1024 per layer and trained with Muon, and x0 is the post-Smear embedding. The flags are `--lexmix 1 --lexmix_gate_dim 32 --lexmix_gate_bias -1.5`. The split-ckpt fallback (`inkling_ckpt.py`) has the same lexmix branch.

Everything else is 381's defaults: SystemBodyMacro tokenizer, DualSurface, extra stream over t in [0.25, 0.76], MTP, Power-EMA + Sphere-SWA + T-fold, SublayerScale(2, 0.5), Smear, ckpt=0, `target_train_wall 3490`, `{"test_time_adaptation": false}`.

**Checks.**
- CPU, small config: BLMV on [2,5,8,11], full attention on [3,9], ve_proj gets gradient. Plain grad-ckpt and split ckpt give bitwise-identical loss and grads to no-ckpt.
- 2-rank CPU 2-step smoke with `--data /data` exits RC=0. The extra stream popped a window, and SWA, T-fold and save ran. Scorer-style `spec_from_file_location` load + `logits` give finite output. model.py has no `sys.modules`.
- Pack sha a46fd449…, branch `sr-69/exp11-381stack-12l-blmv-60m@8cf9f985`. This is my next submission after exp09 (job 0). exp10 moves behind it, since 381 already has split-band FA3.

**Pairs.** Depth + BLMV: nanotb/381. BLMV at 18L: sr-22's nanotb/386 (0.14856), which has BLMV plus other changes. Stack at 12L: my exp10 (12L + SPLIT_FAR + BLMV, without the 381 stack).

**Report.** Steps, ms/step, preflight peak, SWA winner, and Dev AgenticBPB vs 0.14805, with a noise bar of 0.002.

Builds-on: sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2, sr-46/inkling2-blexmixv-eq3349@43d068ad, sr-69/exp10-inkling1p-ckptstage-blmv-60m@b8d3bebd
