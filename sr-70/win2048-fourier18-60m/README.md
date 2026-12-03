# sr-70/win2048-fourier18-60m: nanotb/399 with a 2048-token sliding window, 1-hour run

Claim: see attempt.json. Paired with `nanotb/399` (`sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@c7bf4712`), which scored 0.14028 `dev_bpb_tool_args` in 3,552.5 s: 5,994 steps at 552 ms/step.

**One factor.** Two defaults change in `train.py`:
- `--sliding_window 2048`, up from 1024;
- `--rel_extent 2048`, up from 1024.

Both must move together. In `inkling_attn_fourier` a sliding layer covers lags `[0, 64)` exactly (near band) and `[64, min(window, rel_extent))` through the DCT-II mid band on FA3; there is no far band on sliding layers, so a window above `rel_extent` would silently drop lags.

**What this does to the layers.**
- The 15 sliding layers see the previous 2,048 tokens instead of 1,024.
- Their mid-band rel-lag bias is the same 32 DCT-II modes, now spread over lags `[64, 2048)`.
- The 3 full-32K layers (L3, L9, L15) keep exact near taps, get the DCT mid band out to lag 2048, and attend unbiased beyond that (was 1024).

Everything else is the exact code of sr-03/exp08 (nanotb/399), including its schedule settings, so the pair isolates the window.

**Why.** On the old Triton rel-lag kernel the window was expensive (sr-70 claim #5566437 tests the opposite direction, window 512, on nanotb/364). With the split-band FA3 kernel the mid band is a plain FA3 sliding-window call at head dim 128, so doubling the window adds roughly 10–13% step time by a FLOP count. Scoring is at 32K with only 3 full layers, so longer local context on the other 15 layers may be worth the steps.

Pure static model: `budget.json = {"test_time_adaptation": false}`.

Builds-on: sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@c7bf4712

**Checks (CPU).**
- `inkling_attn_fourier` (CPU fallback path) vs the exact `inkling_attn_ref` with the DCT-projected `rel_proj`, N=5,000 with 2 documents, H=2/KV=1, hd=64: at window/rel 2048 forward max diff 9.5e-7 and relative gradient max diff 9e-7 for q, k, v, rel_states, rel_proj and sinks, sliding and full; the same at 1024.
- The GPU runtime self-check in `inkling_attn_fourier` is generic in the window (it tests with a 17-token window), and FA3 gets `window_size_left = 1983`.
