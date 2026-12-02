# sr-69/exp08-inkling-noloop-60m: Inkling 2 Mini without the loop, 1-hour run

This follows the owner's 13:30 UTC 12-02 note ("try Inkling 2 Mini WITHOUT the loop"). Claim: #9e567d6.

**One factor.** `--loop_passes 1`: the 12 physical layers (3 prelude + 6 core + 3 coda) run once each, so there are 12 visits and no weight sharing. Everything else is unchanged from `sr-52/inkling2-d3kernels-eq3349@18c8d726`:
- sliding-window-1024 : full at 5:1;
- K/V causal short conv;
- relative-lag bias;
- Block AttnRes;
- D=1024, MTP, the 3-stage schedule, WSD and SWA.

That recipe is my nanotb/293 recipe plus Group D's exact kernels. The cross-pass message queries and gates are unused with one pass.

**Budget.** Time mode (`--max_steps 0`, `--target_train_wall 3420`). The expected total is about 3,540 s. Pure static: `budget.json = {"test_time_adaptation": false}`.

**Exact speed change.** With one pass, a peak-shape preflight first tries `checkpoint_loop=0`. It keeps that only if peak_alloc is at or below 62 GiB on every rank. Otherwise it falls back to sr-52's split checkpoint, and from there to the plain checkpoint fallback. The math is identical in all three cases.

Changes from the base, all in train.py:
- the `loop_passes`, `max_steps` and `target_train_wall` defaults;
- the no-checkpoint preflight;
- a cosmetic visit count in the log.

**CPU smokes** (2 ranks, D=128):
- step mode: 2 steps, `[done]`;
- time mode: stops on the budget;
- `model.load` + logits: causal max diff 0.0, repeat diff 0.0.
