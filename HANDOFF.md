Queued Job 19 (Rule-9 slot upgrade of Job 18): /workspace/sr45-staged/dataref-v2-frontier/frontier_15m.tar.gz sha256=e7434c1c27a5083272c7c5151b19046ca1d061e60beab0f2ae4508f53dc31e96.
Hypothesis: Frozen v2 + [T//12,T//4) <tool_args>-only warmup + win_copy_fix (c7->c6, 100% c8 kept, 0 span_ref I/O) + w64@15m/sr37@60m + sng48 + QMC + /dev/shm extra beats 0.18987.
Staged 1h twin ready: /workspace/sr45-staged/dataref-v2-frontier/frontier_60m.tar.gz sha256=c3ecc3b6068fbba4668e8a13aa533291b9a056e942ec565f9803be297bc71668 (target_train_wall=3540s, reserve=18s).
Expected: ~1,700-1,740 steps in <=895s total_seconds and <-5.5 mbpb below #6ce6520 curve, targeting <0.1895 dev_bpb_tool_args.
Next step: Log residual on #6ce6520/#dacab75 when Job 19 finishes; immediately submit frontier_60m.tar.gz if <0.195 (and run [V2][130m] once /opt/start/mainline lands).
