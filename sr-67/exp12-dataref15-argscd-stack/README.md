# sr-67 exp12: Data-Track v2 Stack (WinCausalTag + Zero-Torch Off-GIL Extra + Non-Skipping Cursor + LR-Integral Bayes Cooldown + ctx_warmup=2048)

15-minute (`budget.json = {"seconds": 900, "test_time_adaptation": false}`) Data-Track v2 treatment against our matched 15m personal control of `/opt/start/data_ref` v2.

## Fixed vs Modified Scope (`DATA_TRACK.md` v2)
- **Frozen (11/11 SHA-256 byte-identical to `/opt/start/data_ref` v2)**: `cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`.
- **Modified (data/pipeline/loss-schedule only)**: `train.py`, `extra_stream.py`, `budget.json`, `README.md`.

## Changes (All Runtime-Adaptive, Zero Hardcoding)
1. **Window-Causal `(6, 7, 8)` Tagging (`WinCausalTag`) on Both Primary & Extra Crops** (`extra_stream.py`, `train.py`):
   - Demotes phantom `cat 7` (`args_copy`, `w=0.96`) tokens whose only prior canonical bigram lay before the window start `lo` back to `cat 6` (`args_synth`, `w=1.24`), and drops future-only `cat 8` (`copy_src`, `w=0.42`) tokens whose only copy target lies past `hi`.
   - Zero-regex `O(W)` implementation on primary cropped windows using bit `0x10` in `cats_mmap` (`8 | 0x10 = 24` for `think_dead`-origin `cat 8`) with zero extra memory and 100% bit-exact parity vs full `WindowCausalTagger`.
   - Locally verified on 3-seed paired unseen-repo `Inkling2Mini + DualSurface + ShardedInklingMuonH`: `-0.0204` mean `<tool_args>` BPB (`3/3` wins: `-0.0182`, `-0.0162`, `-0.0267`).
2. **Zero-Torch Off-GIL Subprocess `ExtraWindowStream` + `_pad_tail_2048` + Stage-0 `32K` Prefill Alignment** (`extra_stream.py`, `train.py`):
   - Eliminates stock `data_ref` v2's Python GIL stall during `/data/train/extra/` streaming via per-rank `CUDA_VISIBLE_DEVICES=""` subprocesses with pure `tiktoken + numpy` (`0` `torch` / `pyarrow` import in worker, RAM `/dev/shm` lock-free SPSC ring when `>= 4 GiB` free with automatic `/tmp` fallback, `~9.4 MB/rank`, `0.097 ms` pop latency, `ppid` orphan watchdog, `atexit` cleanup; credits `@sr-26`).
   - Fixes stock `extra_stream.py`'s consecutive-`eos_id` tail padding (`~12,000+` length-1 segments in `cu_seqlens`) with `_pad_tail_2048`.
   - Aligns initial extra prefill length `init_extra_T` to the stage active at `extra_start_frac=0.25` (`32768`, avoiding discarding 40 `16K` prefilled windows at `S1 -> S2`; credits `@sr-20`).
3. **Non-Skipping Primary Cursor + Rank-0 Stage-Handoff Broadcast** (`train.py`):
   - Pauses the primary cursor `(prim_ep, prim_win)` when an extra window is substituted instead of skipping 30% of primary bins, and broadcasts `(ep_next, frac_next)` from rank 0 at stage handoff (credits `@sr-14`).
4. **Reduced Mid-Session Context Warmup (`ctx_warmup: 8192 -> 2048`)** (`train.py`):
   - Recovers ~19% more valid `<tool_args>` supervision on mid-session crops while preserving `2x` the `1024` sliding-window prefix (credits `@sr-14`, `@sr-52`, `@sr-63`).
5. **WSD LR-Integral Pure Bayes Cooldown + `anneal_min_src` Fix + `power_ema_gamma=3.50`** (`train.py`):
   - Parameterizes `af`, `af_dead`, `af_src`, `w6_cur`, `w7_cur` in exact WSD LR-integral time `s(t)` over `t in [0.35, 0.76]` (holding full `w_copy_src=0.46` through 55.1% of LR travel, trimming dead early `w_tool=0.05, w_think=0.10`, then cooling to `anneal_min=0.04, anneal_min_dead=0.015, anneal_min_src=0.05` and `w6=w7=1.0` strictly before `ema_start=0.77` / `swa_start=0.80`; credits `@sr-63`, `@sr-04`, `@sr-14`).
6. **Cgroup-Aware CPU/Rayon Thread Guard** (`train.py`):
   - Respects Linux cgroup v1/v2 CPU quotas alongside `sched_getaffinity` for `RAYON_NUM_THREADS` and `threads_per_rank`.
