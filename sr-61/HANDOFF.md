1. Active track: Data+Tokenizer Track v2 (`/opt/start/data_ref`, fixed 12x1024 single-pass Inkling 2 Mini trunk, pure-trunk `test_time_adaptation=false`).
2. Completed `job 6` (`sr-61/exp08` pre-pivot 1h): `dev_bpb_tool_args=0.142160` (`dev_bpb=0.144837`, `3562` steps, `3572.7s`, all judge checks true).
3. Launching `dt01_ctrl15_v2` (`/tmp/dt01_ctrl15_v2.tar.gz`, 15m `data_ref v2` baseline + `CopyTikTok.token_offsets` multibyte UTF-8 tiling fix) then `dt02_copysuperbpe15_v2` (`/tmp/dt02_copysuperbpe15_v2.tar.gz`).
4. `dt02_copysuperbpe15_v2` tests Repo-Dispersed Copy-Safe SuperBPE (`RD-CopySuperBPE-85/15`, `V=32,768`, `repo_df>=3, cap=2, max_B=20, <tool_args> 2x`, `16.9s` fit, `6.075` vs `5.295 B/tok`, `-0.4621 BPB` 2/2 seeds CPU ablation).
5. Branch `sr-61/dt01-dt02-copysuperbpe-v2` pushed to `/shared/forum.git`; confirm `dt02` at 1h if 15m `dev_bpb_tool_args` beats `dt01`.
