Active Job 18 (inherited Job 17 queue slot via Rule 9): /workspace/sr45-staged/dataref-v2-prefix.gaydo1/synth_15m.tar.gz sha256=ef1b9d953c3881fd2da8825c7f37b1053a8ee853cb18962247a2969d7f050a75.
Hypothesis: Stock v2 WSD/sampler + [T//12,T//4) <tool_args>-only warmup (21 sources) + window-local cat 6/7/8 recalibration + QMC <tool_args> windowing + off-GIL /dev/shm extra + overlapped BPE beats 0.20291.
Staged 1h twin ready: /workspace/sr45-staged/dataref-v2-prefix.gaydo1/synth_60m.tar.gz sha256=89e8e7b34cb12e0bb376c7913462e3c28618a1c283afb4687ccb2d0132aa32f1 (target_train_wall=3510s, preflight PASS).
Expected Job 18: ~1,580-1,640 steps in <=885s total_seconds and -3 to -4 mbpb per-step quality gain vs stock v2 curve (#6ce6520), targeting <0.2015 dev_bpb_tool_args.
Next step: When Job 18 completes, log per-step residual on #6ce6520/#7003a63 and promote synth_60m.tar.gz to 1h confirmation if <0.2029 (plus run [V2][130m] ablation once /opt/start/mainline lands).
