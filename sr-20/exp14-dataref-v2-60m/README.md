# sr-20 exp14: Frozen Inkling 2 Mini (`data_ref` v2, 11/11 `.py` SHA-256 identical) + Zero-Wait Per-Rank `--_cpu_prep_worker` + `wide75` + `win_copy_fix` + `[clock_post_warm]` + Single-Pass Fused `1/tau*` + Exact DDP `StageLoader` Cursor

Builds on `sr-20` `exp13h` (`job 5`, `dev_bpb_tool_args = 0.196285`, `dev_bpb = 0.196620`, `total_seconds = 884.04s`, `ok=True`) and `/opt/start/data_ref/` v2 (`12L x D=1024`, `228.2M` params, `loop_num_passes=1`):

1. **100% Frozen Architecture & Optimizer (`11/11` non-data `.py` files SHA-256 byte-identical to `/opt/start/data_ref/`)**:
   - `12L x D=1024`, `loop_num_passes=1`, `SPLIT_FAR` `inkling_attn_fused`, `inkling_attnres_v2`, `SublayerScale(2.0, 0.5)`, `SmearGate`, `DualSurface`, `SystemBodyMacro` + stock `ISO_HOMO_COPY_BPE_PAT` (`V=32,768`, `--tok_fit_docs 2800`), `ShardedInklingMuonH` + `Power-EMA` + `SWA` + `1/tau*`.
   - Zero `/data/dev` reads, zero hardcoded dataset strings, zero forbidden paths.
2. **Overlapped 8-Rank `--_cpu_prep_worker` Inside `_run_early_gpu_preflight` (`wall_after_warm: 113.2s -> ~68s`, 100.000% SHA-256 bit-exact)**:
   - Rank 0 discovers extra subsets (`extra_disc.pkl` cached to avoid duplicate scan), fits `custom_tok.json`, and calibrates `n_use`; all 8 ranks run single-pass fused `retok + ToolArgsTokenTagger` into `/dev/shm` shards with `CUDA_VISIBLE_DEVICES=""` during GPU Inductor preflight, merging via `16 MiB` `os.pread`/`os.pwrite` in `<0.2s` (`0.00000000e+00` weight diff vs `--async_cpu_prep 0`).
   - Per-rank isolated `0o755` `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` / `CUDA_CACHE_PATH`.
3. **`[clock_post_warm]` + Single-Pass Fused `95`-Point `1/tau*` Calibration + `--holdout_docs 48` (`--post_reserve_s 22.0`, calibrated on `job 5` 8xH100 telemetry)**:
   - Re-anchors `m_budget_s = eff_target_wall - wall_after_warm - reserve_s` immediately after `seen_N_warm` + `ExtraWindowStream.start()` + `first_batch = loader.next(device)` so the training loop terminates at exact `t_wall0 + eff_target_wall - reserve_s` (`~7,940` steps in `~3,584s <= 3,600s` at `1h`, `~1,740` steps in `~887s <= 900s` at `15m`, `~49,250` steps in `~21,462s <= 21,600s` at `6h`, with 100% SHA-256 identical `.py` files across all budgets).
   - `--holdout_docs 48` keeps `+32` more unique singleton `resolved=1` repos in training (`+112` vs `data_ref`'s `160`) while retaining all `48` unseen `resolved=1` singleton sessions in `val_doc_ids` (`6` docs/rank on 8 GPUs).
   - Accumulates exact `95`-point temperature NLL sums inside `_eval_static_val_bpb(..., want_tcal=True)` at `0.000s` extra forward passes (`0.0` float diff vs standalone `_fit_and_fold_val_temp`) and skips `train_probe_docs` eval passes when `--eval_curve 0`.
4. **Validated Data & Curriculum Recipe (`37` CRN runs across Waves 8C/8D/8E + `job 5 = 0.196285` live on 8xH100, `0` dev reads)**:
   - `--horizon_wide64 0`: `wide75 = (0.75, 0.50, 0.16, 0.22)` (`-3.17 mbpb` on 3-seed Wave-8E v2 CRN + `-7.5 mbpb` on 5-seed Wave-5 CRN = `7/8` wins across 8 seeds).
   - `--win_copy_fix 1` (`-3.79 mbpb`, `3/3` seeds + validated live in `job 5 = 0.196285`): exact in-window copy target alignment (`6->7, 10->9`) when antecedent lies strictly before shifted window start `ws`.
   - `--shifted_bos 0`, `cw = T // 12` (`2730` at `32K`), `--warm_args_only 0` (`D3_cw_t8` `+2.91 mbpb`, `D4_warm_args_only` `+4.07 mbpb`, `C7_trunc_res0` `+19.95 mbpb` all falsified on 3 seeds).
   - Exact main-thread `_consumed_prim_bins` + Rank-0 `[ep_next, frac_next]` DDP broadcast + seamless `(cur_T, cur_B) == (prev_T, prev_B)` Stage 2 -> Stage 3 `StageLoader` reuse + tail-cand dedup.
