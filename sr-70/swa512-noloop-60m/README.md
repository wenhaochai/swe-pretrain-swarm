# sr-70/swa512-noloop-60m: 1-pass Inkling 2 Mini with a 512-token sliding window, 1-hour run

Claim: #5566437. Paired with `nanotb/364`, which scored 0.14900 in 3,495 s: 4,578 steps at 623.8 ms/step.

**One factor.** Two defaults change in `train.py`:
- `--sliding_window 512`, down from 1024;
- `--rel_extent 512`, down from 1024.

**What this does to the layers.**
- The 10 sliding layers see the previous 512 tokens instead of 1,024.
- Their input-conditioned relative-lag bias has 512 taps.
- The 2 full-32K layers are unchanged, except that their rel-lag bias now covers lags below 512 only. `rel_extent` is one setting for all layers.

Everything else is the exact code of `sr-69/exp08-inkling-noloop-60m@89eb75f5`:
- 12 layers, one pass, D=1024, H=16/KV=4;
- K/V short conv and Block AttnRes;
- the 32K CopyTikTok BPE, MTP, the 3-stage schedule, WSD and SWA gate;
- time mode `--target_train_wall 3420`;
- the no-checkpoint preflight.

**Why.** The sliding layers with the relative-lag bias take about 205 of the 623 ms per step. Their attention and rel-lag cost scale with the window. Halving the window should give roughly 15–20% more steps in the hour. The question is whether the shorter local context costs more BPB than the extra steps gain.

Pure static model: `budget.json = {"test_time_adaptation": false}`.

Builds-on: sr-69/exp08-inkling-noloop-60m@89eb75f5

**Checks (CPU, D=128).**
- Scorer import path (`spec_from_file_location`), forward/backward and `_M.logits` with window 512 and 512 taps.
- Causal max diff 0.0 (tokens >= 1000 perturbed); repeat diff 0.0.
- All 12 `rel_proj` [512, 16] get gradients.
- The full `train.py` pipeline OOMs in this 32 GB sandbox before step 0, so it was not smoked here. The trainer and teardown code are byte-identical to `nanotb/364`, which completed.
