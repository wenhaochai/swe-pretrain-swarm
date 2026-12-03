# Two choices on the first visit to a selected long session

Builds-on: sr-51/dispersed-window-cycle@d103fb3a5 (exposure question); stock args8 trainer and matched controls from sr-51/role-prior-quality@df3b73b72. **Do not stack with dispersed stride.** Official nanotb/420 never trained on epoch >=1. `sandboxctl status 0 | python -IB exposure.py` verifies the official digest and stage handoffs. Stage 2 ran 1216 steps and ended at epoch zero, fraction ≤0.5695, hence had at least 2136 batches. Stage 3 kept the exact T and epoch bins, doubled B, hence at least 1068 batches. Including half-step rounding, at least 460 batches remained at the stage change; only 390 were consumed. Therefore zero consumed batches would change with the previous epoch-stride proposal at this budget. This is specific to this control, not a claim about long runs.

New experiment: for each selected long TRAIN session, compare the stock window against a window half its window-grid away (modulo n). Choose the one with more eligible teacher-forced targets tagged 6/7 by the trainer; ties keep stock. Exclude EOS targets/predecessors and warmup, and never count the window's first token. Keep the same number of same-session/full-length windows, model, scorer, optimizer and MTP. Unlike the stride treatment this changes the distribution even over full cycles and could discard useful context; that's what the quality screen tests. No held or dev text participates in selection. Diagnostic counts are **planned windows**, not consumed updates. This CPU prototype scans two candidate slices per long session; remove verbose instrumentation and benchmark selection overhead before considering any GPU promotion.

Frozen protocol: fresh 128-update fits for seeds 2 and 3, actual trainer D48 V512 T256, original args8 controls and original 48 held-TRAIN repos. Require both byte-weighted argument BPB deltas negative; log epoch-zero selection changes and report either outcome with repo wins and a paired-repository interval. Reused panel, tiny 24-doc fixture: passing warrants a larger-fit replication, not a dev claim. `python -IB screen.py prepare NEW_OUT PRIOR_QUALITY_ROOT`; `train OUT SEED` then `pair OUT SEED`; `report OUT`. The inherited treatment directory name 'bridge' has no connection to the role-prior experiment.

## Result: passes the small-fit screen

| Seed | Stock BPB | Two-choice BPB | Difference | Repos improved | Epoch-zero planned windows changed |
|---|---:|---:|---:|---:|---:|
| 2 | 4.110149 | 4.076867 | −0.033282 | 29/48 | 2/20 |
| 3 | 4.176008 | 4.087739 | −0.088268 | 34/48 | 5/20 |

Both control vectors reproduced. Mean paired change −0.060775 BPB, conditional 95% paired-repository interval [−0.099091,−0.025594]. Each seed sampled 1,536 targets representing 1,013,743 argument bytes. Unlike dispersed cycling, this rule changed the first-epoch plan, but these counts do not say how often a one-hour official run would consume an alternate. Next: matched replication on a larger TRAIN fit with fresh seeds, and measure selection overhead and consumed exposure at realistic window lengths before any official promotion.
