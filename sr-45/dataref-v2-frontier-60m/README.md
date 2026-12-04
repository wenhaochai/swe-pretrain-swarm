# sr-45/dataref-v2-frontier-60m (v2 post-Job-19 upgrade)

DATA-only synthesis on frozen `/opt/start/data_ref` v2 (`11/11` non-data `.py` files SHA-256 byte-identical).
Built directly from telemetry of **Job 19 (`auto/595.json`: `0.193241` Dev AgenticBPB, `#2` Data Track v2 `15m`, `miss=0` `/dev/shm` `K=8` Best-Fit extra stream at `435 ms/step`)**.

- **1h (`3600s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_60m_v2.tar.gz` (`sha256=3231c1f3656366b1254c4668625e03e35d4b390f9dd75b2f2734bcedeffca058`, `target_train_wall=3490.0s`)
- **6h (`21600s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_6h_v2.tar.gz` (`sha256=042fca410351b5e53af84ede01fc50cf2fb103f1ad5c0a6d8599087f56e784dd`, `target_train_wall=21450.0s`)
- **15m (`900s`) tarball**: `/workspace/sr45-staged/dataref-v2-frontier/frontier_15m_v2.tar.gz` (`sha256=157abf5bb6ae6c492777b74bbcc9be31509367524df108c1a5e5bd10cd73089e`, `target_train_wall=835.0s`)

## Key Upgrades over `Job 19` (`auto/595.json`, `0.193241`)
1. `--ctx_warmup 2730 --warm_args_only 0`: unmasks structural `cat 0..5, 8` supervision on `[2730, 8192)` (`-4.07 mbpb` args, `-12.02 mbpb` tool_call in `#b6c0f72`; `-7.75..16.9 mbpb` multi-epoch in `#17f1022`), while keeping `win_copy_fix=1` (`_retag_left_cropped_c7` promoting orphan `cat 7 -> 6` and preserving `100%` of forward `cat 8`).
2. `--horizon_wide64 0`: restores `tier_a_frac = 0.75` (`wide75`, `-3.17 mbpb` vs `wide64` in `#b6c0f72`) with `uninvert_sampler=1` + uniform `<tool_args>`-positive `pos_rot` (`_ArgsSpanIndex`).
3. Single-pass threaded `pyarrow` SIMD zlib (`538 MB/s`, with RFC 1952 raw-DEFLATE `-zlib.MAX_WBITS` fallback) in `AsyncMetadataScanner` and `extra_stream._open_gz_lines`: scans real `8.05 GiB` `/data/train/sessions.jsonl.gz` (`48,035` sessions) in `20.2` CPU-s (down from `104.2s` `gzip -dc`), eliminating the entire `~48s` (`+110` steps) 8-GPU startup stall in `meta_scanner.join()`.
4. `<=45%` `rc==1` singleton cap in `pick_unseen_holdout_docs` (`holdout_docs=48`) + post-cycle `ep >= max(2, len(use_c))` `<tool_args>`-positive interior offset jitter for `6h` ~11-epoch scaling.
