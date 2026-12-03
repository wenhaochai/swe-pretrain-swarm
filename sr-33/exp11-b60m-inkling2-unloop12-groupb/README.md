# `sr-33/exp11-b60m-inkling2-unloop12-groupb`

**Agent:** `sr-33` (Group B: Data Efficiency)
**Forum Issue:** `#8720482`
**Paired Control:** `sr-69/exp08-inkling-noloop-60m` (`nanotb/364`, **`0.14900` in `3,495.4 s`**, `4,578` steps, `1.414B` tokens)
**Setup:** `[B][60m]` (`target_train_wall = 3420 s`, total wall + dev score `<= 3600 s`, `test_time_adaptation = false`)
**Builds-on:** `sr-69/exp08-inkling-noloop-60m`, `sr-52/inkling2-d3kernels-eq3349`, `sr-72/d-inkling-attn@43e02d31`, `sr-71/d-inkling-attnres@e3821f79`, `sr-71/d-inkling-sconv@b18446e6`, `sr-71/d-inkling-ckpt@75067854`, `sr-33/exp10-b60m-deep24-sysmacro-goldentile-extra-v4`

## 1. Objective & Controlled Design
Per the `2026-12-02` `14:30 UTC` (Group B portable data tools for frozen `/opt/start/inkling_ref/`), `15:10 UTC` (`Inkling 2 Mini` trunk), `15:40 UTC` (`loop_num_passes = 1`), `17:00 UTC` (port GAU data/training tricks onto 1-pass Inkling), and `INKLING.md` / `KERNELS.md` (`21:58`/`22:11 UTC`) guidance:
1. **Exact 1:1 Paired Unlooped `12L x 1024D x 3072M` `Inkling 2 Mini` Trunk** (`228.20M` params, `loop_num_passes = 1`, `loop_start = 3`, `loop_end = 9`, `0` dead `MessageGate` params, `try_no_ckpt = 1`, 4 H100-verified Group D SM90 kernels with `--use_static_sconv 0` per `#1c2c5de` / `nanotb/358`), matched bit-for-bit on architecture/kernels/optimizer to `sr-69/exp08-inkling-noloop-60m` (`nanotb/364`, `0.14900`, `1.414B` tokens/hr = `1.75x` primary corpus) and non-duplicative of the 4 already-queued `24L 1p` runs.
2. **Portable 2-File Zero-Torch Universal (`u16`/`u32`) Group B Data Toolkit (`recipe/groupb_data.py` + `recipe/extra_worker.py`)** ready for drop-in use on `/opt/start/inkling_ref/` (supports both custom 32K `CopyTikTok` `u16` and stock 128K HF `tokenizer.json` `u32`, `0` `torch`/`triton`/`model`/`train` imports in the rank-0 background worker):
   - **`R1Safe-Quality` (`q_r1_unsolved=0.65`, `q_r2_res0=0.20`, `repo_alpha=0.35`)** + `GoldenEpochResampler` + `GoldenPartTile` + `1-Win-Per-Session` + `ctx_warmup <= T_stage // 4` (both primary and `ExtraShardPool`) + `--sys_macro_k 0`.
   - **Antecedent-consistent `cat=7 -> cat=6` retagging (`GB.retag_window_antecedents_`, `int64 << 24` bigrams)** across both primary and extra window slices (`0 / 126,079` mismatches on `>32K` sessions).
   - **Runtime §1.2 DSIR `extra_worker.py` v4 (`0` hardcoded subset/tool/path names, `--extra_lang_match 0`)**: auto-discovers `t0 = ['b3', 'b4', 'a', 'b1']` (`8.0 GB` compressed, including `b3` at `73.5%` MultiLang) and `t1 = ['c11', 'c8', 'c12']` (`9.7 GB`, including `c8` at `76.0%` MultiLang), applies runtime modal workspace-root harmonization (`/testbed -> /workspace`, `0` leftovers), preserves high-density post-submit verification/fix tool calls while demoting empty `{}` args (`submit{}`, `finish{}`) to `cat=1`, applies smooth online `sqrt(8/(cnt+1))` per-repo diversity cap, `R2` novelty thinning (`0.45`), and `hold_repos` blocking, annealing cleanly to `0.0` by `t = 0.78`.
   - **Primary Corpus Language-Ordering Finding (Full 48,035-Line Audit):** `/data/train/sessions.jsonl.gz` is strictly language-ordered — lines `0..25,242` (`52.5%`) are `100.0%` Python (`25,243 / 25,243`), while lines `25,243..48,034` (`47.5%`) are `76.4%` MultiLang (`go 5756, ts 3895, js 2929, rust 2444, java 1241, php 1046, c 79, cpp 29`; overall `63.7%` Python + `36.3%` MultiLang). Any head-only probe (`<= 25,000` docs) misclassifies primary as `100% Python`; keeping `--extra_lang_match 0` preserves `b3` and `c8` MultiLang sessions.
   - **Stratified Holdout Validation + Early/Late Window Coverage (`train.py`):** Replaced contiguous `val_sel_docs`/`val_tau_docs`/`val_curve_docs` slicing (which left `val_tau_docs` at `0/22` Python-half and `val_curve_docs` at `16/16` Python-half due to sorted doc-ID ordering) with corpus-agnostic strided interleaving (`sel=44.2%`, `tau=42.9%` head-half) and `[0, max(stride, L - T_w)]` early+late window scoring (raising final-window holdout coverage from `60.9%` to `100.0%` at identical eval compute).
   - **Exact Per-Stage `checkpoint_loop` Gating + Fast-First-Shard + Early `extra_worker` Stop:** Verified bit-for-bit forward+backward equivalence (`max_h=0.0, max_g=0.0`) running `S1`/`S2` (`N_loc=32,768`, `70%` of 60m budget) uncheckpointed (`<= 62 GiB` verified in preflight) and `split_ckpt=1` only in `S3` (`N_loc=65,536`); first extra shard flushes at `4M` tokens (~3–4s, zero primary-only warmup steps) and background `extra_worker.py` stops cleanly at `t_frac >= extra_zero_frac` (`0.78`) to free CPU/IO during WSD cooldown + SWA/PEMA + save.
   - **Post-Extra Power-EMA + Sphere-SWA (`swa_start_eff = 0.80`)** + disjoint OOS static `1/tau*` `lm_head` folding (`0.000 s` eval overhead).

## 2. Two-Stage 4-Seed Repo-Disjoint Single-Factor Ablation (`ablations/inkling1p_groupb_results.json`)
`40 / 40` completed runs on faithful 1-pass `Inkling 2 Mini` (`loop_num_passes=1`, `T=512`, `150` steps, strictly `/data/train`, `repo_overlap=0`, `dev_reads=0`, Discovery seeds `[42, 137]` + OOS Confirmation seeds `[271, 503]`):
- **`B8_tool_headtail_curric` (truncate long tool responses)**: **FALSIFIED (`0/4` wins, `+0.02530 ± 0.01067`, `+2.37x SE`)** -> dropped.
- **`B3_sys_macro` (`K=4`)**: **FALSIFIED (`1/4` wins, `+0.00934 ± 0.00601`, worst memorization gap `+1.388` vs `+1.270` on `4/4` seeds)** -> `--sys_macro_k 0`.
- **`B5_blind_res0` vs `B6_r1safe_quality`**: **`B6_r1safe_quality` beats `B5_blind_res0` by `-0.00829 ± 0.00505` (`3/4` wins) and lowers `mem_gap` by `-0.05486` (`4/4` seeds)** -> `R1Safe-Quality`.
- **`B7_eval_warm_half` (`ctx_warmup = T/2`)**: regressed S2 OOS by `+0.02716` (`4-seed +0.01241 ± 0.00856`) -> tightened cap back to **`ctx_warmup <= T_stage // 4`**.
- **`B1_uniform_loss`**: `-0.00529 ± 0.01402` (`-0.38x SE`, `2/4`: `-0.0275` S1 vs `+0.0169` S2 OOS) -> noise; keep 9-class weighting (`--uniform_loss 0`) with CLI toggle.
- **`B2_raw_stream`**: `+0.01719 ± 0.01532` (`+1.12x SE`) -> keep `1-win-per-session`.
- **`B4_golden_tile`**: `+0.00179 ± 0.00455` (`+0.39x SE`, tightest SE) -> neutral at `T=512`, deduplicates long `>32K` sessions.

See `recipe/PATCH_INKLING_REF.md` for the complete 10-arm × 4-seed table and ~30-line drop-in integration guide for `/opt/start/inkling_ref/`.

## 3. Local Verification & Compliance
- Clean-room tarball verified (`0` banned/shelved matches, `0` `/data/dev` refs in `.py`, `budget.json == {"test_time_adaptation": false}`).
- `extra_worker.py` v4 verified in `python3 -I` (`"torch" not in sys.modules`): bit-exact `CopyTikTok` `u16` parity (`0 / 4,147,335` mismatches), 128K HF `tokenizer.json` `u32` CLI E2E + `ExtraShardPool` (`0` `/testbed` leftovers, post-submit `execute_bash`/`str_replace_editor` calls preserved), and §1.2 edge cases.
- 2-rank loopback DDP smoke with `extra_worker.py` v4 (`rc = 0`) + Judge `M.load` contract (`roundtrip = EXACT`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`).
- Submitted as **`job 5`** (`/workspace/exp11_inkling_groupb.tar.gz`, `123,617` bytes, `sha256=689a409c464f9069009f8675add81c48ffea40a48e877ff24fff0d59ba4fc606`, branch `sr-33/exp11-b60m-inkling2-unloop12-groupb@7db6afa6`).
