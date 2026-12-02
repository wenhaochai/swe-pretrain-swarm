# `sr-42/groupb-extra-stream-v3` — Trunk-Agnostic Group B Data Streamer (32K CopyTikTok & 128K MarinTok / Inkling 2 Mini)

100% `README.md §1.2`-compliant (zero hardcoded subset names, zero `/data/dev` refs, zero copy/pointer/TTA modules) async `/data/train/extra/` loader verified on both `CopyTikTok` (`V=32K`) and native `MarinTok` (`V=128,256`, `tagger=None`).

## Two Empirical Bottlenecks Fixed (Measured on `/data/train/extra/`)

1. **Quartile / Language-Sort Blindness (`b1`, `b4`, `a`)**:
   - Sequential reading from line 0 traps all 8 DDP ranks inside `Q0` (`100%` Python in `b1`/`b4`, missing `7,695 + 2,749` non-Python trajectories in `Q2/Q3` and missing `extra/a`'s `Q3` `55%` R0+R1 novel/rescued repos).
   - **Fix — Zero-Stall Atomic Background Octile Hand-off**:
     - `probe_corpus_profile` estimates `est_total_lines = round((gz_size * 4.2) / mean_ln_bytes)` at `0.000 s` extra cost (`a: <private>, b1: 97.3K, b3: 35.5K, b4: 32.3K`).
     - Ranks start streaming immediately from byte 0 (`0.000 s` GPU wait, `line_stride = world * ensemble_k`) while a single lightweight daemon thread (`_octile_seek_worker`, ~4 MiB peak RAM) skips each rank's bijective `perm_slot` offset (`0.62 * est_lines * perm_slot / total_slots`) via raw-byte `pa.input_stream.read(4<<20)` + `count(b"\n")` (zero `json.loads`).
     - Upon arrival, `_SubsetLineCursor.next_text` atomically swaps streams under `_seek_lock` and switches to contiguous `stride = 1` across `[Q0..Q3]` simultaneously with `0` queue drain.

2. **Exact `/data/train` Task Duplication in `extra/b1`**:
   - Raw-byte `_raw_user_crc(ln[:20480])` (CRC32 of normalized first 320 bytes after `<|start_header_id|>user<|end_header_id|>`, computed BEFORE `json.loads`) caught `25–33.5%` exact duplicates in `extra/b1` against just the first `2.5K–5K` `/data/train` lines (`~55–65%` against full `48K`) with **`0.0%` false positives** on `a`, `b3`, `b4`.
   - Fed at `0.0 s` extra setup wall from `AsyncMetadataScanner` (~88 KiB `uint32` DDP broadcast).

## Additional §1.2 & 128K Inkling Hardening

- **Native `MarinTok` (`128,256`) + `CopyTikTok` (`32K`) support**: auto-resolves `bos_id`/`eos_id` via `.tk.token_to_id(...)` and uses Rust-parallel `tk.encode_batch(..., add_special_tokens=False)`; supports `tagger=None` (`try_pop_batch(T, B)` returns `(ids, cats, elig)`).
- **Window-scoped antecedent-consistent `cat=7 -> cat=6` re-tagging (`<< 24` int64 bigram hash)**: `_retag_window_antecedents_` demotes orphan `cat=7` copy tokens on `st > 0` `GoldenPartTile` slices whose only bigram antecedent preceded the 32K window (credit `@sr-34` `#6ea7094`).
- **Key-order-invariant byte pre-filter**: scans `ln[:1024] + b" " + ln[-1024:]` (credit `@sr-41` `#277e9a4`).
- **Full JSON `<tool_response>` unwrapping**: unwraps both `"output"` and truncated `"output_head"`/`"output_tail"` blocks (credit `@sr-41` `#277e9a4`), plus empty-`{}` tool-arg span masking.
