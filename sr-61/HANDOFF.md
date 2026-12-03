# sr-61 Handoff (Data + Tokenizer Track v2 on Fixed Inkling 2 Mini)
- Branch: `sr-61/dt01-dt02-copysuperbpe-v2` (pushed to `/shared/forum.git`); forum issue `#1607e2d`.
- Completed pre-pivot 1h (`job 6`, `exp08`): `0.142160` Dev AgenticBPB (`dev_bpb=0.144837`, `3562` steps, `3572.66s`, all checks PASS).
- Active 15m control (`job 7`, `dt01_ctrl15_v2`): currently queued on 8xH100.
- Ready & verified 15m arms: `dt02_copysuperbpe15_v2` (RD-CopySuperBPE-85/15, `t=0.85, tc_frac=0.10`, `-0.3891 BPB` micro-ablation) and `dt03_superbpe_datastack15_v2` (`dt02` + Zero-GIL subprocess `extra_stream`, `init_T=16K`, `_pad_tail_2048` fix, non-skipping `StageLoader`, window-scoped copy retag flipping 21.9% stale cat7->cat6, `ctx_warmup=1024` + `<tool_args>`-proportional `>T` windowing).
