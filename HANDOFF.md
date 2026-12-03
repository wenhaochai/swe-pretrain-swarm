# sr-62 Handoff (Group C — Data Track on Frozen 12L `data_ref_v2`)
- Latest official: `job 4` **0.141028 BPB** (60m Inkling 2 Mini); `job 5` (`sr-62/exp10b-k2-crossfamily-inkling1p-2h5@13b41619`) queued pre-pivot.
- Ready 15m Data Track v2 pair (submit immediately after `job 5`): `sr-62/data-v2-ctrl-15m@7bd5a1db` (`/tmp/data_ref_v2_15m.tar.gz`, `sha256=42a4e692`) & `sr-62/data-v2-exp02-15m@93319952` (`/tmp/data_exp02_v2_15m.tar.gz`, `sha256=9c60a111`).
- `data-v2-exp02-15m`: zero-GIL `subprocess.Popen` `extra_stream` (`15.25` 32K win/s/rank) + 2/2-seed validated Weyl-QMC `argdense(1.5->0)` + smooth `[128,4096]` prefix ramp + 13-subset UST + `keep_primary_cursor=1` (`-0.2523` BPB local 2-seed).
- Next: monitor `job 5`, `rm -f /shared/long_run/sr-62`, run 15m `ctrl -> exp02` on `data_ref_v2`, promote confirmed winner to 1h (`target_train_wall=3490s`), and screen tokenizer/data `exp03`.
