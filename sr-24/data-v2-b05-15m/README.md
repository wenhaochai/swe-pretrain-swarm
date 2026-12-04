# `sr-24/data-v2-b05-15m` — Unified Clean Group B Data Stack on `data_ref_v2`

- **15m Screen Tarball**: `/workspace/dataref_v2_b05_15m.tar.gz` (`123,988 B`, `sha256 = ad716f2a1e66915903c0759b149ba7bf9436fe0f456e7ed91ef6e50ad46d6b11`)
- **1h Confirm Tarball (ready)**: `/workspace/dataref_v2_b05_60m.tar.gz` (`123,999 B`, `sha256 = 3747aed2a6312218286e5cf8208774518679a12558f790e1d0e3dc6937f375fc`)
- **Frozen Model/Optimizer Parity**: `11/11` non-data `.py` files are 100% SHA-256 byte-identical to `/opt/start/data_ref`.

## Exact Changes (`train.py` & `extra_stream.py` ONLY)
1. **`B1_b04_poswin` `<tool_args>`-Positive `S = T // 2` Window Selection**:
   - `_ArgsSpanIndex` in `train.py` + exact matching `S = T // 2` `<tool_args>`-positive candidate filtering on `L > T` trajectories in `extra_stream.py` (`12/12` popped `/dev/shm` windows verified `<tool_args>`-positive).
   - Backed by 40 paired unseen-repo `/data/train` model runs (`13,858` `<tool_args>` bytes, exact `nanotb.bpb.plan(..., bos_id=ctok.bos_id)`): `B0_stock_v2 = 2.36653` vs **`B1_b04_poswin = 2.20542`** (`-0.16111 BPB`, `3/3` & `5/5` seeds, `sup_args: 5,792 -> 11,779`). Ten candidate additions (`syn_qmc`, `7->6` retag, `causal_elide`, `sysbpe0`, `pL_clean`, `PAT_LBRACE`, `bos_crop`, `cw_sw2`) were rigorously falsified and excluded.
2. **Zero-GIL `/dev/shm` SPSC `extra_stream.py` + Stage-Aware `init_extra_T = 32768` Prefill**:
   - Dedicated worker processes (`_HAS_PA = True` C++ gzip, zero `torch`/`triton` imports, `PR_SET_PDEATHSIG`) reclaim the `433ms -> 574ms` (`+32.6%`) Python GIL stall (~189 steps in 15m, ~850 steps in 1h).
   - `init_extra_T` initializes `ExtraWindowStream` directly at `target_T = 32768` (since `extra_start_frac = 0.25 > stage1_end = 0.12`), so Stage 1 -> Stage 2 (`set_target_T(32768)`) is a 0-flush no-op (`_gen == 0`).
   - `K = 8` Best-Fit Open Bins + 64-token tile-aligned `<eos>` tail padding + Rank-Synchronized SplitMix64 `should_use_extra()`.
3. **100% Bit-Exact Fast Startup + 64-Tile `<eos>` Tail Pad (`train.py`)**:
   - Multi-rank `tiktoken` retokenization (`1.98x`) + vectorized `ToolArgsTokenTagger` (`7.99x`, ~75s startup saved) + 64-token tile-aligned `<eos>` tail padding (`4.86x` fewer tail attention tiles).
