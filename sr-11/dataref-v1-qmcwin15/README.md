# `[Data-Track][15m]` `sr-11/dataref-v1-qmcwin15` — Treatment `T1`: `sf`-Aware Weyl QMC `<tool_args>` Window Selection + Shard-Preserving Repo `bulk_rotate`

## Reference & Strict Data-Track Compliance (`/opt/start/data_ref` `v1`)
- **Reference control**: `job 2` (`sr-11/dataref-v1-ctrl15@c2c8fe22`, verbatim `/opt/start/data_ref` `v1` `nanotb/381` `18L x D=1024` `loop_num_passes=1` Inkling 2 Mini at `budget.json = {"seconds": 900, "test_time_adaptation": false}`, `--target_train_wall=790.0`).
- **Strict Trunk/Optimizer Freeze**: `12/14` `.py` files (`model.py` and all SM90 kernels, `ShardedInklingMuonH` / `RowEq-AdamH`, lexical/surface helpers) are **100% SHA-256 byte-identical** to `/opt/start/data_ref`. Only `train.py` and `extra_stream.py` are touched (`0` `/data/dev` reads, `0` hardcoded repo/tool/subset strings, `test_time_adaptation = false`).

## Single-Axis Hypothesis (`T1` vs `ctrl15`)
1. **`sf`-Aware Weyl QMC `<tool_args>`-Density Window Selection (`--arg_win_gamma=2.0`, `--arg_win_alpha=0.02`, `--arg_win_stride_div=4`)**:
   - In `data_ref`, sessions longer than `T` (`16K` / `32K`) draw a uniform random start offset `off in [0, L - T]`, wasting a large fraction of gradient compute on windows dominated by multi-thousand-line `cat -n` `<tool_response>` dumps with few or zero post-`ctx_warmup` (`sf = min(ctx_warmup, T // 2)`) scored `<tool_args>` tokens, and revisiting overlapping regions across epochs.
   - `build_arg_block_prefix` precomputes a parallel 64-token block prefix sum of `cats_mmap in {CAT_ARGS_SYNTH, CAT_ARGS_COPY}` (`<0.2s`), scores candidate strides `S = max(64, T // 4)` strictly on the post-`sf` scored span `[off + sf, off + T]` (`w_k = cnt_k^gamma + alpha * mean(cnt^gamma)`), and inverts the CDF at a per-session golden-ratio Weyl low-discrepancy quasirandom phase `u = (phi_doc + (ep + 1) * INV_PHI) mod 1` (applied identically in `ExtraWindowStream`).
   - Verified on `/data/train`: **`+33.0%` scored `<tool_args>` tokens** and **`+14.4%` unique 3-epoch `<tool_args>` coverage** at `T=16,384`, and **`+12.6%` scored `<tool_args>` tokens** at `T=32,768` (`4/4`-panel pre-pivot local ablation won by `-0.1406` BPB).
2. **Shard-Preserving Weyl Intra-Shard Repo Dispersion + Coprime Epoch Rotation (`--bulk_rotate=1`)**:
   - Replaces uniform intra-shard bin shuffle with per-repo Weyl phase sorting so multi-window sessions from the same repository are maximally spaced across the epoch instead of clustering into adjacent steps, while rotating shard order by coprime stride across epochs (`0` cross-rank boundary breakage).
