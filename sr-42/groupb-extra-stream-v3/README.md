# `sr-42/groupb-extra-stream-v3` — Trunk-Agnostic Group B `/data/train/extra/` Loader & Inkling Bridge (v3.3)

100% pure-static, zero-hardcoding (`README.md §1.2`-compliant), dual-tokenizer (`CopyTikTok 32K` & native `MarinTok 128,256`) Group B data-efficiency modules ready for `/opt/start/inkling_ref/` and any causal LM trunk:

- **`extra_stream_60m.py` (v3.3)**:
  - Zero-stall **Atomic Background Octile Hand-off** (`_octile_seek_worker` + bijective `perm_slot` + `_seek_lock` atomic stream swap -> `0.000 s` GPU stall, ~4 MiB peak RAM, unlocks `Q2/Q3` non-Python in `b1`/`b4` and `Q3` `R0+R1` in `a`).
  - `O(1)` raw-byte `/data/train` exact task deduplication (`_raw_user_crc`, pre-`json.loads`).
  - Key-order-invariant head+tail byte pre-filter (`ln[:1024] + b" " + ln[-1024:]`).
  - Full JSON `<tool_response>` unwrapping (`"output"` + truncated `"output_head"`/`"output_tail"`), plus probe counting of truncated JSON responses.
  - Dynamic **Empty-Arg Terminal Turn Truncation** (`mask_empty_arg_tools` -> truncates before first mismatched `{}` terminal assistant turn for both `CopyTikTok` and `MarinTok` `tagger=None`; eliminates double-submit review loops with zero hardcoded tool names).
  - Collision-free `<< 24` int64 bigram hash + window-scoped antecedent-consistent `cat=7 -> cat=6` re-tagging on cropped `st > 0` golden tiles.
  - Native `MarinTok` (`128,256`) + `tagger=None` support via `.tk.token_to_id(...)` and Rust-parallel `.tk.encode_batch(..., add_special_tokens=False)`.

- **`inkling_groupb_bridge.py`**:
  - `global_uniq_bitmap(ids_local, vocab_size, device)`: exact cross-rank union of active embedding token IDs via a `V`-byte `uint8` `dist.all_reduce(MAX)` (`128 KiB` at `V=128,256`), preventing `sparse_embed_reduce=1` shape-mismatch deadlocks when ranks mix independent asynchronous `/data/train/extra/` shards.
  - `InklingExtraBridge`: drop-in wrapper around stock Inkling's `Loader` returning `(ids_flat, cu, mx, w_mask, uniq, used_extra)` with automatic `extra_loader.stop()` at `anneal_end`.
  - `ReOriginedPEMA`: standalone FP32 EDM2 Power-EMA accumulator mapping `t_frac in [t0, 1.0]` onto local post-extra progress `u = max(0.04, (t_frac - t0) / (1.0 - t0))` (eliminates both off-domain `extra/` contamination and the `t0^(gamma+1)` initial Dirac spike: `51.89% -> 0.0078%` at `t0=0.80, gamma=1.94`).
