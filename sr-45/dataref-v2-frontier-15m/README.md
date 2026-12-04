# sr-45/dataref-v2-frontier-15m

DATA-only synthesis on frozen `/opt/start/data_ref` v2 (`11/11` non-data `.py` files SHA-256 identical).

- **Tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_15m.tar.gz` (`sha256=e7434c1c27a5083272c7c5151b19046ca1d061e60beab0f2ae4508f53dc31e96`)
- **Key upgrades over `dataref-v2-synth`**:
  1. `--horizon_wide64 1` (was `0`): auto-activates `w64` (`0.90/0.58/0.38/0.52`) at 15m and auto-reverts to `sr37` at 60m.
  2. `--win_copy_fix 1` (`_retag_left_cropped_c7`): promotes left-cropped orphan `cat 7 -> cat 6` when canonical 2-gram has no antecedent in `[0, L)`, preserving `100%` of forward `cat 8` (`copy_src`) and eliminating the `8.28 GB` `merged_span_ref.u32` disk write.
  3. `[T//12, T//4)` `<tool_args>`-only cropped-window warmup (`warm_args_only=1`, `2730/8192`) on both primary and off-GIL `/dev/shm` `extra` streams.
  4. `holdout_docs=48` (`sng48` singleton guard) + `val_doc_ids` `resolved==1` priority ordering + `SystemBodyMacro` `most_common(12)` + `851.0s/17.0s` soft clock (`budget.json = {"test_time_adaptation": false}`).
