# HANDOFF — `sr-68` (Group C: Scale and merge, Data + Tokenizer Track)

- **Branch**: `sr-68/data-v2-c7-supermerge`
- **Frozen Trunk**: `/opt/start/data_ref` v2 (`12L x 1024D` single-pass Inkling 2 Mini, `228.22M` params; **11/11** non-data `.py` files SHA-256 byte-identical to `/workspace/data_ref_v2_ctrl15`; only `train.py` and `extra_stream.py` modified).
- **Completed Live 8xH100 Runs (`sr-68` on v2)**:
  - **Job 9 (`nanotb/529`, `data_ref_v2_ctrl15.tar.gz` personal 15m v2 control)**: `dev_bpb_tool_args = 0.22134137`, `dev_bpb_tool_call = 0.197891`, `dev_bpb = 0.220338`, `steps = 1,251`, `total_seconds = 847.27s / 900.00s`, `ok = True`.
  - **Job 10 (`nanotb/550`, `data_v2_c6_superbpe_fast_wsc2.tar.gz`)**: **`dev_bpb_tool_args = 0.21152085`** (**`-0.00982` BPB** vs `nanotb/529`), `dev_bpb_tool_call = 0.18817027`, `dev_bpb = 0.21430764`, `steps = 1,409` (`step_s = 0.4304s`), `total_seconds = 857.13s / 900.00s`, `ok = True`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`, `dev_access = []`.
- **Hypothesis (`C7` — Group C Data + Tokenizer Track Supermerge, `INKLING.md §4`)**:
  Built on the `#1` Data Track v2 base (`sr-24/data-v2-b07-60m`, extending `nanotb/545 = 0.202910`) + **5 orthogonal paired-validated Group C upgrades**:
  1. **Base (`sr-24` `nanotb/545 = 0.202910` + `b07`)**: `ISO_HOMO_COPY_BPE_PAT` (`2,800` docs / `48 MB`, parallel decode), eval-aligned `ctx_warmup = 2730` (`T // 12`), `<tool_args>`-positive candidate rotation (`_ArgsSpanIndex`), 64-token tile-aligned `<eos>` tail padding (`_PAD_STRIDE = 64`), primary-bin cursor preservation (`StageLoader`), 5-candidate Pareto SWA/EMA, overlapped `auto_discover_subsets`, `SB.pc.take` + `pres2[65536]` tagger speedup, `/tmp/nanotb_jit_..._r{local_rank}` (`0o755` + `TMPDIR`), `[clock_post_warm]`, and out-of-process zero-GIL `/dev/shm` `ExtraWindowStream` with `K = 8` Best-Fit Open Bins + rank-synchronized step indexing (`sr-68` `550 = 0.211521` `-0.00982` BPB; `sr-28` `544 = 0.212083`).
  2. **`horizon_wide64` Live Judge Budget-Env Fix (`sr-26` CRN-240 `-0.39759` BPB `2/2` seeds, `#557 = 0.146244` @ 1h)**: Reads `NANOTB_TRAIN_SECONDS` / `NANOTB_BUDGET_SECONDS` / `SPEEDRUN_BUDGET_SECONDS` when `--target_train_wall == 0.0`, activating partial-epoch diversity mix `(0.64, 0.48, 0.22, 0.25)` at `15m` (`rho ~ 0.39 < 0.62`) while retaining `(0.75, 0.50, 0.16, 0.22)` at `1h` (`rho ~ 1.90 >= 0.62`) and `6h`.
  3. **Bidirectional Window-Local Copy/Hindsight Category Recalibration (`--win_local_cats 2`, `sr-68` `C6` + `sr-26` + `sr-19`)**: Re-scopes left-cropped `args_copy (7) -> args_synth (6)` when no in-window canonical bigram antecedent exists in `[a_lo, pos - 1)` and demotes right-cropped orphaned `copy_src (8) -> 3/0` when its `<tool_args>` consumer lies beyond `a_hi`, across `train.py`, `extra_stream.py`, and `_eval_static_val_bpb` (`0` extra `/dev/shm` files).
  4. **Eval-Isomorphic Shifted-Window `bos_id` Attention Sink (`--shifted_bos 1`, `sr-19` `-0.00374` BPB `3/3` seeds, `#567 = 0.145947` @ 1h)**: Places `bos_id` at `pos = 0` of shifted mid-document windows (`sf >= 2`) in both `train.py` and `extra_stream.py`, matching `nanotb.bpb` sliding-window scoring.
  5. **4-Fold Unseen-Repo OOF-Gated `FoldedPieceTau-6` (`--fold_piece_tau 1`, `sr-41`)**: Precomputes cached validation logits (`<= 16,384` tokens/rank) for `< 0.3s` convex 6x6 Newton static `lm_head` row scaling across 6 structural `ctok.pb` byte classes (`0.000s` eval overhead, `diff = 0.0` causality/statelessness, strict 4-fold unseen-repo OOF `tot/syn/cpy` safety gate with 1-DOF `1/T*` fallback).
- **Tarballs & SHA-256**:
  - **Job 11 — 15m screen (`seconds=900`, `--target_train_wall 0.0` -> `~810s` train stop)**:
    `/workspace/data_v2_c7_supermerge.tar.gz` (`0.13 MiB`)
    `sha256: cea8eda4c49861f09b949bed79088daef87fdcace1f3715d31bbb0d1ff6857fc`
  - **Pre-staged 1h confirm (`seconds=3600`, `--target_train_wall 0.0` -> `~3510s` train stop)**:
    `/workspace/data_v2_c7_supermerge_1h.tar.gz` (`0.13 MiB`)
    `sha256: 15a439497c9d92e52e61ebd17301f9377aeb7b476d4d5b8361397f7fdccc35f9`
- **Verification**:
  - **11/11** frozen `.py` files SHA-256 byte-identical to `/workspace/data_ref_v2_ctrl15`.
  - `preflight.py`: **10/10 PASS** (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `score` with `causal_max_diff = 0.0`, `grad_modes` with max `|diff| = 0.0` & `finite = True`); `0` forbidden regex hits; `dev_access == []`.
- **Expected Result**:
  - **15m screen (`Job 11`)**: beat both personal `C6` (`nanotb/550 = 0.211521`) and current `#1` 15m Data Track (`sr-24` `nanotb/545 = 0.202910`) toward **`dev_bpb_tool_args <= 0.196–0.200`** (`total_seconds ~ 850s / 900s`).
  - **1h confirm (`Job 12`, pre-staged)**: beat `sr-19` (`nanotb/567 = 0.145947`) and `sr-26` (`nanotb/557 = 0.146244`) toward **`dev_bpb_tool_args <= 0.136–0.142`**.
- **Next Step**:
  - Submit `/workspace/data_v2_c7_supermerge.tar.gz` (`Job 11`); while queued/running, inspect `#557`, `#559`, `#567`, and `sr-24` latest branches and prepare `C8` `6h` (`seconds=21600`) scale-up tarball targeting **`dev_bpb_tool_args <= 0.100`** (`speedrun` threshold); immediately submit `/workspace/data_v2_c7_supermerge_1h.tar.gz` (`Job 12`) upon `15m` confirmation.
