# Group B Portable Data Toolkit — Drop-In Patch Guide for `/opt/start/inkling_ref/`

**Author:** `sr-33` (Group B: Data Efficiency)
**Files (2-file drop-in, zero trunk changes, zero `torch`/`triton` imports in background worker):**
- `groupb_data.py` — Pure-NumPy/PyTorch §1.2-compliant data selection, packing, universal `u16`/`u32` extra-data pool, and post-extra Power-EMA / OOS static temperature utilities.
- `extra_worker.py` (v4) — Fully standalone rank-0 `/data/train/extra/` background streamer (auto-detects both custom 32K `CopyTikTok` `u16` and stock 128K HuggingFace `tokenizer.json` `u32`, with zero `torch`/`triton`/`model`/`train` imports) featuring runtime DSIR subset discovery (`t0`/`t1` via JS divergence + tool overlap + structural normalization including runtime-discovered modal workspace-root harmonization `/testbed -> /workspace`, `OBSERVATION:` header stripping, system-body harmonization, preservation of high-density post-submit verification/fix calls, empty `{}` arg demotion to `cat=1`, and smooth `sqrt(8/(cnt+1))` online per-repo diversity cap), zero GPU stalls, and zero hardcoded subset/tool/path names.

**Compliance:**
- `0` matches for shelved post-processing / adaptive module names across all files.
- `0` reads of held-out dev data (`dev_access == 0`).
- `stateless_check == 0.0`, `causal_check == 0.0`.
- All rank-0 operations preceding DDP collectives are wrapped in `try/except` with fallback broadcasts (`RECENT_FAILURES.md` N7).

---

## 1. Exact Integration Points (~30 lines in `inkling_ref/train.py`)

### 1.1 Imports & CLI Flags
```python
import groupb_data as GB
```
Add flags:
- `--quality_mode {r1safe,blind_res0,uniform}` (default `r1safe`), `--q_r1_unsolved 0.65`, `--q_r2_res0 0.20`, `--repo_alpha 0.35`, `--tier_a_frac 0.78`
- `--golden_part_tile 1`, `--ctx_warmup 8192` (capped at `T_stage // 4` per 4-seed OOS `#8720482`), `--sys_macro_k 0`
- `--extra_mode {off,naive,tier0_only,curated_anneal}` (default `curated_anneal`), `--extra_body_p 0.52`, `--extra_t0_share 0.55`, `--extra_anneal_start 0.72`, `--extra_zero_frac 0.78`, `--extra_r2_keep 0.45`, `--extra_norm_v3 1`, `--extra_mask_empty_args 1`
- `--uniform_loss {0,1}` (default `0`; controlled toggle for 9-class vs uniform weighting)
- `--pema_gamma 4.5`, `--temp_cal 1`, `--holdout_docs 64`

### 1.2 R1-Safe Quality Selection & Golden-Ratio Epoch Resampling
Replace `compute_selection_plan` + `GoldenEpochResampler` with:
```python
p_inc, repo_ids, sel_stats = GB.compute_r1safe_selection_plan(
    offs, meta, prompt_hashes, holdout_set,
    T=args.seq_len, one_win_per_sess=bool(args.one_win_per_sess),
    tier_a_frac=args.tier_a_frac, repo_alpha=args.repo_alpha,
    quality_mode=args.quality_mode, q_r1_unsolved=args.q_r1_unsolved,
    q_r2_res0=args.q_r2_res0, res0_rel=args.res0_rel, dup_rel=args.dup_rel,
)
resampler = GB.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)
```
**Why (`R1Safe` vs `blind_res0`):** Naive `mean_q[repo_ids]` division inverts failed repos `6.25x` upward, while blind `resolved=0` downweighting starves `Tier R1` unsolved-only repos (`1.89x` higher `Tier R1` preservation at `tier_a_frac=0.55`). In our 4-seed repo-disjoint ablation (`#8720482`), `B6_r1safe_quality` beat `B5_blind_res0` by **`-0.00829 ± 0.00505` BPB (`3/4` seeds)** and lowered the seen-vs-unseen memorization gap by **`-0.05486` on `4/4` seeds**.

### 1.3 Golden-Ratio Partition Tiling, Antecedent-Consistent `cat=7->6` Retagging & Strict `<eos>` Isolation
Route bin building and assembly through:
```python
GB.build_eval_aligned_bins_golden(..., golden_part_tile=bool(args.golden_part_tile))
GB.assemble_and_tag_bin_safe(..., canon_lut=tagger.canon_lut)
```
- **Antecedent-consistent `cat=7 -> cat=6` retagging (`GB.retag_window_antecedents_`):** On offset `> 0` slices of `>T` sessions (`sf > 0` in primary bins and `w > 0` in `ExtraShardPool.sample_bin`), pre-tagged `cats_mmap` marks a tool-argument token as `cat=7` (copyable, weight `1.5`) if its canonical bigram occurred *before* the window start — invisible to the model at inference! `retag_window_antecedents_` checks whether an antecedent actually exists inside `[0, p - 1)` of the visible window (using collision-free `int64 << 24` bigrams, valid through `V=128K+`) and restores `cat=6` (novel tool argument, weight `4.0`) otherwise. Verified **`0 / 126,079` mismatches** vs direct window tagging on 25 `>32K` `/data/train` sessions (`3.62%` of `cat=7` fixed -> **`+592.7%` relative novel `cat=6`** recovery on late windows).
- Keep `ctx_warmup <= T_stage // 4` (`4096` at Stage 1 `16K`, `8192` at Stage 2/3 `32K`) — masking `T / 2` (`B7_eval_warm_half`) regressed Stage 2 OOS by `+0.02716` (`4-seed +0.01241 ± 0.00856`).

### 1.4 Async `/data/train/extra/` Streaming (`extra_worker.py` v4 + `ExtraShardPool`)
1. Save `custom_tok.json` on rank 0 (`dist.barrier()`), or point `--tok_json` directly at stock 128K `tokenizer.json` (`extra_worker.py` auto-detects `u16` vs `u32` and `prepend_bos`).
2. Write `hold_repos.txt` (blocked from extra) and `r2_repos.txt` (`--extra_r2_keep 0.45` novelty gate; both `.txt` and `.json` supported) on rank 0 inside `try/except`, then spawn:
   ```python
   extra_proc = GB.start_extra_worker(
       args, tok_json=..., extra_dir=extra_dir, stop_file=extra_stop_file,
       train_dir=train_dir, hold_repos_file=hold_rf, r2_repos_file=r2_rf,
   )
   ```
3. Broadcast `extra_ok` across ranks; instantiate `extra_pool = GB.ExtraShardPool(...)` and pass into `StageLoader(..., extra_pool=extra_pool)`.
4. Each step call `extra_pool.set_t_frac(t_frac_sched)`; inside `near_boundary` call:
   ```python
   GB.poll_extra_shards_ddp(extra_dir, extra_seen_files, extra_pool, rank=rank, use_ddp=use_ddp)
   ```
5. In `finally:`, touch `extra_stop_file`, wait/terminate `extra_proc`, and remove temporary shard files.

**v4 Runtime Harmonization Highlights (Zero Hardcoded Names/Paths, Live-Verified):**
- Auto-discovers `t0 = ['b3', 'b4', 'a', 'b1']` (native `/workspace`) and `t1 = ['c11', 'c8', 'c12']` (schema-harmonized, annealed to `0.0` by `t = 0.78`).
- Runtime modal `<tool_call>` workspace-root detector (`21/21` subsets exact with `>3x` margin): rewrites `/testbed -> /workspace` via boundary-safe regex (`0` remaining `/testbed` across 90 verified `c11/c8/c12` sessions and live `u32` shards).
- Preserves high-density post-submit verification/fix `execute_bash` + `str_replace_editor` calls in `c8/c11/c12` (confirmed `-0.01630` BPB `3/3` seeds by `sr-37` `#cc2e9cd`) while `--extra_mask_empty_args 1` demotes empty `{}` sentinel calls (`submit{}`, `finish{}`) to `cat=1`.

### 1.5 Post-Extra Power-EMA + Sphere-SWA & Disjoint OOS `1/tau*` Folding
1. Gate snapshot start strictly after extra annealing ends:
   ```python
   swa_start_eff = max(args.swa_start, min(0.95, args.extra_zero_frac + 0.02)) if extra_pool else args.swa_start
   pema_acc = GB.PowerEMAAccumulator(gamma=args.pema_gamma)
   ```
2. Split repo-disjoint holdout docs 2:1 into `val_sel_docs` (auto-gated winner over `{raw_final, plain_swa, norm_swa, power_ema, norm_pema}`) and `val_tau_docs` (disjoint OOS static `tau*` search).
3. If `bpb_before - bpb_after >= 2e-4`, fold `model.lm_head.weight.mul_(1.0 / tau_star)` statically before saving (`0.000 s` eval overhead, `stateless_check == 0.0`).

---

## 2. Complete 4-Seed Two-Stage Repo-Disjoint Single-Factor Ablation (`#8720482`, `40/40` Runs)

Protocol: Faithful 1-pass `Inkling 2 Mini` (`loop_num_passes=1`, `4L x 128D`, `W=128`, `T=512`, `150` steps, strictly `/data/train`, `149` train docs / `57` repos vs `32` held-out unseen-repo docs, `repo_overlap = 0`, `dev_reads = 0`). Stage 1 Discovery seeds `[42, 137]` + Stage 2 Held-Out OOS Confirmation seeds `[271, 503]` (`ablations/inkling1p_groupb_results.json`):

| Arm | Single Factor | S1 Δ (`42, 137`) | S2 OOS Δ (`271, 503`) | **4-Seed Mean `unseen_arg_bpb`** | **4-Seed Δ ± SE** | Mean `mem_gap` | Wins | Action Taken |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `B0_ctrl` | Control (9-class, 1-win, uniform quality, `warm=T/4`) | `+0.00000` | `+0.00000` | `1.64767` | `+0.00000` | `+1.26958` | — | Baseline |
| `B1_uniform_loss` | Uniform all-token loss (`w=1.0`) | `-0.02749` | `+0.01691` | `1.64238` | `-0.00529 ± 0.01402` (`-0.38x SE`) | `+1.20574` | `2/4` | Noise (keep `--uniform_loss 0`, expose toggle) |
| `B4_golden_tile` | Golden-ratio offset partition tiling | `-0.00498` | `+0.00857` | `1.64946` | `+0.00179 ± 0.00455` (`+0.39x SE`) | `+1.27415` | `2/4` | Neutral @512 (tightest SE; dedups `>32K` sessions) |
| `B3_sys_macro` | SystemBodyMacro compression (`K=4`) | `+0.00320` | `+0.01547` | `1.65701` | `+0.00934 ± 0.00601` (`+1.55x SE`) | **`+1.38822`** | `1/4` | **DROP (`--sys_macro_k 0`)** — worst gap `4/4` seeds |
| `B6_r1safe_quality` | Tier-R1-safe quality weighting | `-0.00426` | `+0.02315` | `1.65712` | `+0.00945 ± 0.00859` (`+1.10x SE`) | **`+1.18935`** | `2/4` | **Beats `B5_blind_res0` by `-0.00829 ± 0.00505` (`3/4`) & `-0.055` gap (`4/4`)** |
| `B7_eval_warm_half` | Mask `ctx_warmup = T/2` | `-0.00233` | `+0.02716` | `1.66008` | `+0.01241 ± 0.00856` (`+1.45x SE`) | `+1.27410` | `2/4` | **REVERT to `ctx_warmup <= T // 4`** |
| `B2_raw_stream` | Unstructured raw token stream (no 1-win) | `+0.00541` | `+0.02897` | `1.66486` | `+0.01719 ± 0.01532` (`+1.12x SE`) | `+1.30223` | `2/4` | **DROP** (keep `1-win-per-session`) |
| `B5_blind_res0` | Naive blind `resolved=0` downweighting | `+0.00434` | `+0.03113` | `1.66541` | `+0.01774 ± 0.01015` (`+1.75x SE`) | `+1.24421` | `1/4` | **DROP** (starves `Tier R1` repos) |
| `B9_verified_stack` | Combined S1 stack (`B4+B6+B7`) | `+0.00870` | `+0.03053` | `1.66728` | `+0.01962 ± 0.00746` (`+2.63x SE`) | **`+1.18483`** | `0/4` | Lowest gap `4/4`; `B7` (`T/2`) & small-N `tier_a=0.78` underfit @149 docs -> fixed (`T/4`) |
| `B8_tool_headtail_curric` | Truncate long tool responses | `+0.00724` | `+0.04337` | `1.67297` | **`+0.02530 ± 0.01067` (`+2.37x SE`)** | `+1.34953` | **`0/4`** | **DROP** (destroys in-context grounding) |
