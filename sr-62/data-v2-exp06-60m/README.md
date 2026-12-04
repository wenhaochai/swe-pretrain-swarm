# sr-62/data-v2-exp06-60m — Data Track v2 (Frozen 12L Single-Pass Inkling 2 Mini)

11/11 non-data `.py` files are SHA256-identical to `/opt/start/data_ref/` (v2). Only `train.py` and `extra_stream.py` are modified (`budget.json` = 3600s).

## Verified 8xH100 Data-Side & Throughput Stack
1. **Stock `ISO_HOMO_COPY_BPE_PAT` (`V=32,768`, `tok_fit_docs=2800`, `tok_fit_max_mb=48.0`)**:
   - Retires the `128`-char / SuperBPE pretokenizer modification after 8/8 real 8xH100 `T=32,768` runs (`nanotb/505,519,523,530,533,538,549,563`) regressed per-step BPB by `+0.0045..+0.0289` due to surface-token alignment mismatch across `<tool_response>` copy spans and `<tool_args>`.
   - Retains stock `ToolArgsTokenTagger` `6/7/8` (`wsc2=OFF`), stock WSD `MTP/anneal` (`lrint_pure_cool=OFF`), and failed-trace inclusion (`#865dc39`).
2. **Dual-Threshold Target-Aligned Cropped Warmup (`[T//12, T//4)` `<tool_args>`-only `{6, 7}` in `train.py` & `extra_stream.py`)**:
   - Synthesizes `sr-45` `nanotb/542` (`res = -0.00277`, `-2.82 mbpb` paired `#1` per-step win) and `sr-24` `nanotb/545` (`0.202910`, `#1` overall):
     - Uncropped `<=T` / `w=0` windows (`sf == 0`): full native 9-category supervision across `[0, L)`.
     - Cropped `>T` windows (`sf = T // 12 = 2730` at `32K`): `[0, 2730)` pure context warmup (`2.67x` `1024`-SWA hops), `[2730, 8192)` `<tool_args>` (`cats in {6, 7}`) ONLY (preserving 100% of `nanotb/545`'s `<tool_args>` tokens while masking noisy ungrounded early `cat 0/3/4/5` tokens per `nanotb/542`), `[8192, L)` full 9-category supervision.
3. **`_ArgsSpanIndex` (`has_args(lo_w + 2730, hi_w)`) + `horizon_wide64` + Non-Skipping `_rank_perm` Primary Cursor** (credits `sr-24` `nanotb/545`).
4. **Full Recipe-Neutral 8xH100 Throughput Stack (`~1,600+` steps in `~874s <= 3600s`)**:
   - **100% Overlapped Rank-0 `--fit-tok-json` + `auto_discover_subsets` + `AsyncMetadataScanner` underneath `_run_early_gpu_preflight` (`~92s`)**: hides the entire `~25s` BPE fit (`t_tok_fit ≈ 0.0s` post-preflight, `+55–65` extra 32K steps over `nanotb/545`).
   - **Zero-GIL out-of-process `/dev/shm` `mmap` ring-buffer `extra_stream.py`** (`spawn` OS workers + SPSC pipes + `K=8` Best-Fit Open Bins) + `PyArrow` `pc.take` + `pres2[65536]` + threaded `os.pwrite` retok/pretag + `_PAD_STRIDE=64` Triton tile-aligned `<eos>` padding + collapsed 2-stage `(16K x 16) -> (32K x 8)` + 5-candidate Pareto SWA/EMA (`post_reserve_s=34.0`) + `N0` `0o755` `_jit_root`/`TMPDIR` (credits `sr-24` & `sr-52`).
