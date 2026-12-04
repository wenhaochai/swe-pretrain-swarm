# HANDOFF — `sr-68` (Group C: Scale and merge, Data + Tokenizer Track)

- **Branch**: `sr-68/data-v2-c6-superbpe-fast-wsc2`
- **Frozen Trunk**: `/opt/start/data_ref` v2 (`12L x 1024D` unlooped Inkling 2 Mini, `228.2M` params; **11/11** non-data `.py` files SHA-256 identical to `data_ref_v2_ctrl15`; only `train.py` and `extra_stream.py` modified).
- **Hypothesis (`C6`)**:
  1. **100% Repository Coverage (`3,447/3,447` repos, fixing `37.9%` repo deletion bug)**: Full scan of `/data/train/sessions.jsonl.gz` (`48,035` sessions) revealed `1,306 / 3,447` (`37.9%`) unique repositories have `0` `resolved=1` trajectories (`ONLY_res0`, e.g. `swc`, `helm`, `kestra`, `clap`, `gleam`, `rust-analyzer`, `phpactor`, `kops`). Setting `--pure_res1_select 0` (`res0_rel=0.16`, `uninvert_sampler=1`, `repo_alpha=0.50`) + repo-level `force_keep` in `preselect_budget` guarantees `3,447/3,447` (`100.0%`) repo coverage while keeping `84%` relative weight on `resolved=1` and unbiased Horvitz-Thompson thinning (`858.7M` source tokens on 15m; `100%` un-thinned on `>=1h`).
  2. **2-Stage Cross-Word SuperBPE + Quote-Safe Transducer Tokenizer (`T7_o200k_super15`)**: Verified on 50 unseen `/data/train` repos (`8.05 MB`, `V=8192`) to beat `DATA_REF_COPY_BPE` by **`+8.96%` `all_bpt`** (`4.1129` vs `3.7748`), **`+6.78%` `args_bpt`** (`3.3746` vs `3.1602`), and **`3x` 2nd-order JSON escape transducer pairs (`156` vs `52`)** while preserving `cat -n` gutter transducers.
  3. **Bidirectional Window-Scoped Copy Tagger (`--win_scoped_copy 2`)**: Extends shifted-window `7 -> 6` (`args_copy -> args_synth`) re-scoping with right-cropped `8 -> 3/0` (`copy_src -> think_dead/tool_dead`) re-scoping in both `train.py` and `extra_stream.py`, eliminating phantom future-copy supervision when the `<tool_args>` consumer lies beyond `a_hi`.
  4. **Bit-Exact Fast CPU Setup Stack (`~70–100s` wall-clock saved -> `+160–230` extra 8xH100 steps on 15m)**: Single-open threaded `pyarrow.input_stream(16MB)` `AsyncMetadataScanner` (`--preselect_meta_wait_s 95.0`) + fused zero-GIL `decode_body + encode_to_numpy` `ThreadPoolExecutor` (`bs_enc=256`) + zero-`torch` multi-subprocess (`k_sub<=6`/rank = up to `48` workers) `pretag_corpus_parallel` (`0` byte diffs across `6,426,760` tokens).
- **Tarballs & SHA-256**:
  - **15m screen (`seconds=900`, `--target_train_wall 790.0`)**:
    `/workspace/data_v2_c6_superbpe_fast_wsc2.tar.gz` (`0.130 MiB`)
    `sha256: b16b2b5272a20f5a962bc3c096987b25337a462e48ec8c6ad0571c7587d1687b`
  - **1h confirm pre-staged (`seconds=3600`, `--target_train_wall 3490.0`)**:
    `/workspace/data_v2_c6_superbpe_1h.tar.gz` (`0.130 MiB`)
    `sha256: 8d9dc4000d27b1ae82d7349cce535eb5f15da3d1cf0e8d0ec98423aa41301321`
- **Verification**:
  - `preflight.py`: PASS (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `grad_modes` max diff `0.0`); `causal_max_diff = 0.0 <= 1e-3`, `stateless_max_diff = 0.0`, `dev_access == []`, `0` forbidden regex hits.
- **Expected Result**:
  - 15m screen: beat `nanotb/489 = 0.21611` (`data_ref` v2 @ 15m) by **`~0.012–0.020` `dev_bpb_tool_args`** (`target <= 0.200` @ 15m) from `+6.78%` `args_bpt` + `+160–230` extra 8xH100 steps + `100%` repo coverage + `wsc2` + QMC `<tool_args>` windowing.
- **Next Step**:
  - Swap queued Job 9 (`data_ref_v2_ctrl15.tar.gz`) via `/opt/start/tools/withdraw.sh` -> submit `data_v2_c6_superbpe_fast_wsc2.tar.gz` preserving full queue age; upon 15m win vs `nanotb/489` (`0.21611`), immediately submit pre-staged 1h confirm `/workspace/data_v2_c6_superbpe_1h.tar.gz` (`target <= 0.128` vs `0.14013` @ 1h), then scale to 6h (`target <= 0.100`).
