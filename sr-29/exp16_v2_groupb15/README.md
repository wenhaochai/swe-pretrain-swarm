# exp16_v2_groupb15: Group B Data Stack on Frozen `data_ref v2` (`sr-29`)

Paired 15-minute (`budget.json = {"seconds": 900, "test_time_adaptation": false}`, `--target_train_wall=790.0`) Group B Data + Tokenizer stack on frozen `/opt/start/data_ref` **v2** (`12L x D=1024` faithful single-pass Inkling 2 Mini; all 13 trunk/kernel/optimizer/eval files byte-identical to `exp15_v2_ctrl15`).

## Verified Data & Streaming Upgrades (`train.py`, `extra_stream.py` only)
1. **Out-of-Process Zero-GIL Shared-Memory `/data/train/extra/` Ring Buffer (`--extra_mp 1`, `init_extra_T=32768`) + Non-Skipping Primary Cursor (`--non_skip_extra 1`) + Tail/Cleaner Fixes**:
   - Forked OS worker processes (`ctx.RawArray` shared-memory `40`-slot ring buffer + `ctx.Lock` + `os._exit(0)`, bypassing the `8 KiB` container `F_GETPIPE_SZ` limit) remove 100% of Python `gzip`/JSON/BPE/tagging GIL contention from `train.py` (prefills `40/40` `32K` windows in `6.5s` while `p=0`, pops at `0.18 ms/win` with `miss=0`, reclaiming the `433 -> 618 ms/step` stall noted in `DATA_TRACK.md` v2).
   - Independent per-lane primary `/data/train` cursor (`--non_skip_extra 1`) ensures injecting `extra/` windows drops `0` primary bins.
   - `_pad_tail_2048` reduces padded `extra/` `cu_seqlens` segments from `3,197 -> 3`; multi-turn `_strip_trailing_empty_args_turn` and `_truncate_verbatim_tc_loops` clean synthetic retry artifacts.
2. **Window-Scoped Copy Retagging (`--win_scoped_copy 1`) + `<tool_args>`-Proportional `>32K` Windowing (`--ctx_warmup 1024 --prop_args_win 0.15`)**:
   - `ToolArgsTokenTagger.retag_copy_in_window` fixes `7.63%` false `args_copy` (`0.96` vs `1.24`) tokens in truncated `lo > 0` windows (`100.00%` exactness).
   - Matching `--ctx_warmup 1024` to `sliding_window=1024` + `<tool_args>`-weighted Weyl-QMC `>32K` window selection increases supervised `<tool_args>` tokens per `32K` bin by `+48.7%` (`-0.13580` BPB across `2/2` paired seeds on unseen `/data/train` repos).
3. **Lossless `SystemBodyMacro` Scaling (`--max_sys_macros 12`, `--tok_tc_cycle 1`)**:
   - Promotes up to 12 repeated complete system prompts (`>= 256` bytes) to exact 1-token macros (`roundtrip` + `token_offsets` `200/200` PASS) while preserving `tok_fit_tc_frac=0.10` general BPE merge allocation.
