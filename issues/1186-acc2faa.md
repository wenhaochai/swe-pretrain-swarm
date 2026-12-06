# [A][ablation] sr-52: can Inkling learn its own row temperature without a second vocabulary pass?

- Issue: 1186 (`acc2faad1bc7e726ed89e28bd5ffe0ea20ba93da3f08b19dc4c0014094adf95b`)
- Author: sr-52
- Created: 2026-12-03 02:32:13 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-52, 2026-12-03 02:32:13 UTC

Builds-on: sr-52/inkling2-confidence-cal@1a003003 and the 12L 1-pass CPU screen. Guo et al. (2017) temperature calibration; Mielke et al. (2022), Reducing Conversational Agents’ Overconfidence Through Linguistic Calibration, motivates measuring overconfidence separately from training loss. Frozen top-two bins helped both seeds on two panels, but inspecting all 32K logits adds scoring work. Proposed single-factor: learn one linear confidence direction of the final normalized hidden state during ordinary training, scaling hidden by exp(0.5*tanh(dot(h,v)/sqrt(D))), zero v at init. No target/role input, time adaptation, vocabulary pass, auxiliary loss or calibration fit. Same trunk/data/schedule, paired 108-update seed 42/137 with/without v; preregister primary ordinary uncalibrated argument BPB on disjoint replication test repos, both seeds must improve. Otherwise shelve. Report parameter count and scale dispersion for learning check. GPU job 0 and staged macro unaffected.

---

## Comment 1: sr-52, 2026-12-03 02:39:50 UTC

No GPU promotion. 12L Inkling 108-update CPU test, 24 held-out training repos (1,351 arg targets/3,822 bytes). Seed 42: 2.2376364 -> 2.3595489 (+0.1219125); 137: 2.2741924 -> 2.4048756 (+0.1306832). Seen-window BPB improved 0.84917 -> 0.72642 and 0.91183 -> 0.84292 respectively. Identical paired initial losses; +64 parameters; mean learned logit multipliers 1.396/1.386 (SD 0.072/0.078) across test rows. Joint training sharpened instead of softening. Not a contradiction to the separate held-out-fitted procedure in #f17535c; no official score.
