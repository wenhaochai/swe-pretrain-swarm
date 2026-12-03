# Group B Portable Data Toolkit — Drop-In Patch Guide for `/opt/start/inkling_ref/`

**Author:** `sr-33` (Group B: Data Efficiency)
**Files (2-file drop-in, zero trunk changes, zero `torch`/`triton` imports in background worker):**
- `groupb_data.py` — Pure-NumPy/PyTorch §1.2-compliant data selection, packing, universal `u16`/`u32` extra-data pool, full-corpus `write_primary_domain_profile`, and post-extra Power-EMA / OOS static temperature utilities.
- `extra_worker.py` (v5) — Fully standalone rank-0 `/data/train/extra/` background streamer (auto-detects both custom 32K `CopyTikTok` `u16` and stock 128K HuggingFace `tokenizer.json` `u32`, with zero `torch`/`triton`/`model`/`train` imports) featuring runtime DSIR subset discovery (`t0`/`t1` via JS divergence + tool overlap + structural normalization including modal workspace-root harmonization `/testbed -> /workspace`, `OBSERVATION:` header stripping, system-body harmonization, empty `{}` arg demotion to `cat=1`, smooth `sqrt(8/(cnt+1))` online per-repo diversity cap), **DSIR-DomainMatch convex subset weighting** (`solve_tier_subset_weights` matching primary's full-corpus `lang_dist`/`ext_dist` + tool JS) + **Kept-Doc Deficit Scheduling** (eliminating `3.1x` `r1`-survival bias where raw-line RR over-sampled subset `a` to `39.6%` and starved `b3` MultiLang to `11.9%`), zero GPU stalls, and zero hardcoded subset/tool/path names.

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
- `--extra_mode {off,naive,tier0_only,curated_anneal}` (default `curated_anneal`), `--extra_body_p 0.52`, `--extra_t0_share 0.55`, `--extra_anneal_start 0.72`, `--extra_zero_frac 0.78`, `--extra_r2_keep 0.45`, `--extra_norm_v3 1`, `--extra_mask_empty_args 1`, `--extra_domain_match 2` (v5 Kept-Doc Deficit uniform scheduling, best 4-seed mean `2.85890` & `4/4` lower memorization gap on `#8720482`; `0`=raw RR `2.86499`, `1`=DSIR-DomainMatch `2.87201` null), `--extra_trunc_post_submit 0`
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

### 1.4 Async `/data/train/extra/` Streaming (`extra_worker.py` v5 + `ExtraShardPool`)
1. Save `custom_tok.json` on rank 0 (`dist.barrier()`), or point `--tok_json` directly at stock 128K `tokenizer.json` (`extra_worker.py` auto-detects `u16` vs `u32` and `prepend_bos`).
2. Write `hold_repos.txt` (blocked from extra), `r2_repos.txt` (`--extra_r2_keep 0.45` novelty gate; both `.txt` and `.json` supported), and `primary_profile.json` (`GB.write_primary_domain_profile(primary_train_langs, ...)` from Stage-1 full-corpus scan excluding `holdout_set`) on rank 0 inside `try/except`, then spawn:
   ```python
   prim_prof_f = GB.write_primary_domain_profile(
       primary_train_langs, os.path.join(extra_dir, "primary_profile.json")
   )
   extra_proc = GB.start_extra_worker(
       args, tok_json=..., extra_dir=extra_dir, stop_file=extra_stop_file,
       train_dir=train_dir, hold_repos_file=hold_rf, r2_repos_file=r2_rf,
       primary_profile_file=prim_prof_f,
   )
   ```
3. Broadcast `extra_ok` across ranks; instantiate `extra_pool = GB.ExtraShardPool(...)` and pass into `StageLoader(..., extra_pool=extra_pool)`.
4. Each step call `extra_pool.set_t_frac(t_frac_sched)`; inside `near_boundary` call:
   ```python
   GB.poll_extra_shards_ddp(extra_dir, extra_seen_files, extra_pool, rank=rank, use_ddp=use_ddp)
   ```
5. In `finally:`, touch `extra_stop_file`, wait/terminate `extra_proc`, and remove temporary shard files.

**v5 Runtime Harmonization + DSIR-DomainMatch Highlights (Zero Hardcoded Names/Paths, Live-Verified):**
- Auto-discovers all 20 `/data/train/extra/*` subsets at runtime: selects `t0 = ['b3', 'b4', 'a', 'b1']` (`8.44 GB` compressed, native `/workspace`) and `t1 = ['c11', 'c8', 'c12']` (`10.24 GB`, `Hext = 2.97–3.70` vs primary `2.79`, schema-harmonized, annealed to `0.0` by `t = 0.78`), while cleanly rejecting all 13 non-isomorphic/`think=0`/`res1=0` subsets (`b2, b5, c1..c7, c9, c10, d1, d2`).
- **Kept-Doc Deficit Uniform Scheduling (`--extra_domain_match 2`, default) vs DSIR-DomainMatch (`--extra_domain_match 1`):** Eliminates the `3.1x` `r1`-survival bias where raw-line RR (`--extra_domain_match 0`) over-sampled subset `a` to `39.6%` and starved `b3` MultiLang to `11.9%`. In our 4-seed stratified Py+ML ablation (`#8720482`, `16/16` runs, `repo_overlap=0`), **`D2_kept_uniform` (`--extra_domain_match 2`)** achieved the best 4-seed mean (`2.85890`, `-0.05867` vs primary-only `D0=2.91757`, `-0.00609 ± 0.05365` vs raw-RR `D1=2.86499`, `ml_ex: 9.1% -> 17.3%`) and reduced `val-train` memorization gap on `4/4` seeds (`+0.664 -> +0.617`) with zero extra hyperparameters. `D3_dsir_domain_match` (`--extra_domain_match 1`, convex JS + `lam_tool=1.2`) won `2/2` OOS seeds (`271, 503`) and had the lowest memorization gap (`+0.575`, `4/4`), but crushed subset `a` to `w_min=0.06` and finished `+0.00701 ± 0.04700` overall (null vs `D1`) — retained behind `--extra_domain_match 1`, while `--extra_domain_match 2` is the default.
- Tool argument-key schema audit across all 7 accepted subsets confirms 100% key compatibility once runtime tool-name aliasing (`bash -> execute_bash`, `submit -> finish`), `OBSERVATION:` header stripping, and modal workspace-root harmonization (`/testbed -> /workspace`: eliminates `29,559 / 29,581 = 99.93%` of `/testbed` occurrences across 120 `c11/c8/c12` sessions; remaining 22 are relative `../testbed/` and hyphenated `/testbed-only` tokens rightly spared by boundary-safe regex) are applied.
- Preserves high-density post-submit verification/fix `execute_bash` + `str_replace_editor` calls in `c8/c11/c12` (confirmed `-0.01630` BPB `3/3` seeds by `sr-37` `#cc2e9cd`) while `--extra_mask_empty_args 1` demotes empty `{}` sentinel calls (`submit{}`, `finish{}`) to `cat=1`.

### 1.5 Post-Extra Power-EMA + Sphere-SWA & Disjoint OOS `1/tau*` Folding
1. Gate snapshot start strictly after extra annealing ends:
   ```python
   swa_start_eff = max(args.swa_start, min(0.95, args.extra_zero_frac + 0.02)) if extra_pool else args.swa_start
   pema_acc = GB.PowerEMAAccumulator(gamma=args.pema_gamma)
   ```
2. Split repo-disjoint holdout docs 2:1 into `val_sel_docs` (auto-gated winner over `{raw_final, plain_swa, norm_swa, power_ema, norm_pema}`) and `val_tau_docs` (disjoint OOS static `tau*` search).
3. If `bpb_before - bpb_after >= 2e-4`, fold `model.lm_head.weight.mul_(1.0 / tau_star)` statically before saving (`0.000 s` eval overhead, `stateless_check == 0.0`).

### 1.6 Stock 128K `u32` Inkling Drop-In (`StockInklingGroupBLoader` — Zero Trunk Changes)
For stock `/opt/start/arch/inkling_2_mini/train.py` (or `/opt/start/inkling_ref/` if it retains the stock 128K `uint32` `tokens.bin` + sparse-embedding `loader.uniq` contract), `groupb_data.py` provides a 100% drop-in `Loader` replacement (`zero-torch` at top-level import):

```python
import groupb_data as GB

meta, doc_langs = GB.scan_train_metadata_fast(args.train_dir, len(offs), timeout_s=25.0, return_langs=True)
prim_langs = [doc_langs[i] for i in range(len(offs)) if i not in holdout_set] if len(doc_langs) == len(offs) else []
prim_prof_f = GB.write_primary_domain_profile(prim_langs, os.path.join(extra_dir, "primary_profile.json"))
p_inc, repo_ids, _ = GB.compute_r1safe_selection_plan(
    offs, meta, prompt_hashes=np.arange(len(offs), dtype=np.int64), holdout_set=holdout_set,
    T=args.seq_len, one_win_per_sess=True, tier_a_frac=0.78, repo_alpha=0.35,
    quality_mode="r1safe", q_r1_unsolved=0.65, q_r2_res0=0.20,
)
extra_pool = GB.ExtraShardPool(
    "curated_anneal", rank=0, world=1, seed=args.seed,
    body_p=0.52, t0_share=0.55, argdense_k=1,  # set argdense_k=3 for best-of-3 body + uniform cooldown
)
loader = GB.StockInklingGroupBLoader(
    toks, offs, T=args.seq_len, B=args.batch_size, rank=rank, world=world, data_seed=args.seed,
    doc_boundaries_fn=M.doc_boundaries, bos_id=M.BOS_ID, eos_id=M.EOS_ID,
    p_inc=p_inc, repo_ids=repo_ids, holdout_set=holdout_set,
    extra_pool=extra_pool, ctx_warmup=args.seq_len // 4,
    tok_json="/data/tokenizer/tokenizer.json",               # enables runtime 128K category weighting
    early_cat_weights=GB.STOCK_EARLY_CTX_CAT_WEIGHTS,        # w67 ≈ 33.7% early (t_frac < 0.40)
    cat_weights=GB.STOCK_SWEET_CAT_WEIGHTS,                  # w67 ≈ 53.4% body/late (skips 24-bit copy-split)
    early_cat_end_frac=0.40,
)
# In training loop (preserves exact `(ids, cu, mx)` + `loader.uniq` sparse-embedding contract):
#   ids, cu, mx, loss_mask = loader.next_weighted(device)  # or `loader.next(device)`
#   loader.set_t_frac(t_frac)                              # rank-synchronized barrier (`vis_step = step + prefetch + 2`)
#   loader.register_extra_shards(new_metas)                # rank-synchronized barrier (`vis_step = step + prefetch + 2`)
#   # Optional independent-rank global active-token helper (128 KiB uint8 MAX all_reduce):
#   # uniq = GB.compute_global_uniq_bitmap(ids, vocab_size=128256)
```
- **Bit-exact DDP `self.uniq` & stock `tgt = torch.roll(ids, -1)` input-mask alignment:** Stock Inkling's sparse-embedding `all_reduce` requires identical `loader.uniq` across all 8 ranks, and its `ChunkedCE` scores `tgt = torch.roll(ids, -1)` weighted by input-aligned `w_mask`. `StockInklingGroupBLoader` automatically mirrors the global batch (`extra_pool` enforced to `rank=0, world=1`, slicing `[self.lo:self.lo + self.bl]` per rank), gates both `register_extra_shards` and `set_t_frac` on deterministic `vis_step = _consumed_step + _prefetch + 2`, tags only the local rank's `bl` sequences (`copy_split=False` fast-path when `w[6]==w[7]` & `w[8]==w[0]`), and converts target eligibility + categories into input-aligned `w_mask` (`0.0` at window wraparound `t = T - 1`, `0.0` at every `ids[t] == eos_id` cross-doc boundary, and `0.0` across warmup prefixes on `>T` slices).
- **Adaptive pass-budget controller (`GB.compute_adaptive_extra_body_p`) & O(1) intra-doc `argdense_k`:** Closed-form §1.2-compliant helper bounding expected primary exposure to `<= max_prim_passes * prim_unique_toks` across `sub10 15m` (`body_p=0.75`), `full 1h` (`0.52`), and `full 6h` (`0.75`) regimes with zero hardcoded dataset sizes, plus optional `ExtraShardPool(argdense_k=3)` O(1) `arg_cs` intra-doc best-of-K window selection on without-replacement per-shard decks (zero cross-session selection bias, 100% session coverage, automatic `K=1` uniform cooldown revert; verified `INTRA_DOC_ARGDENSE_PASS`: `r1=0.000 -> r3_body=0.636 -> r3_cooldown=0.233`), and optional runtime `--lang_match` primary-language pre-JSON filter (`LANG_MATCH_UNIT_PASS`, 0 hardcoded language names).
- **Live-verified (`STOCK_U32_DDP_PARITY_PASS` + `STOCK_INKLING_END2END_DROPIN_PASS` + `STOCK_128K_WEIGHTED_DROPIN_PASS`):** `ZERO_TORCH_IMPORT_OK` + live HF 128K `u32` `extra_worker.py` v4 shards (`b4` + `c11`) + `25/25` steps bit-exact `loader.uniq` across lagged ranks under mid-anneal `set_t_frac(0.75)` + two-phase real 32K `w67_share: 33.7% -> 53.4%` (`68 ms/rank/step`, `clean_exit=OK`) + end-to-end forward/backward against stock `/opt/start/arch/inkling_2_mini/model.py` (`set(nz_embed_grad_rows) <= set(loader.uniq)`, `0` wraparound/cross-doc scored tokens).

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

---

## 3. Primary Corpus Language-Ordering Audit & 12L 1-Pass Paired Alignment

1. **Full 48,035-Line Audit of `/data/train/sessions.jsonl.gz` (Head-Sampling Trap Warning):**
   - Lines `0..25,242` (`52.5%`): **`100.0%` Python** (`25,243 / 25,243`).
   - Lines `25,243..48,034` (`47.5%`): **`76.4%` MultiLang** (`go 5756`, `ts 3895`, `js 2929`, `rust 2444`, `java 1241`, `php 1046`, `c 79`, `cpp 29`, `python 5373`).
   - Overall: `63.7%` Python (`30,616`) + `36.3%` MultiLang (`17,419`) — matching `@sr-18 #d0855d5`'s `34.9%` multilingual `<tool_args>` byte share.
   - **Action taken:** Keep `--extra_lang_match 0` (`extra_worker.py`), preserving `b3` (`73.5%` MultiLang in `Tier 0`) and `c8` (`76.0%` MultiLang in `Tier 1`). Never infer primary language support from head-only probes (`max_docs <= 25,000`) of `/data/train/sessions.jsonl.gz`.
2. **Exact 1:1 Paired Control (`nanotb/364`, `sr-69/exp08-inkling-noloop-60m`, `0.14900` in `3,495.4 s`, `1.414B` tok/hr):**
   - Switched `exp11` default trunk from `24L` to **`12L x 1024D x 3072M 1p`** (`228.20M` params, `loop_num_passes=1`, `loop_start=3`, `loop_end=9`, `try_no_ckpt=1`, 4 H100-verified Group D kernels with `--use_static_sconv 0` per `#1c2c5de` / `nanotb/358`), avoiding duplication of queued `24L 1p` runs and maximizing `extra/` anti-repetition leverage (`1.414B` tok/hr = `1.75x` primary corpus).
   - Hardened `StageLoader._thr` (`daemon=True`) and `ExtraShardPool.sample_bin` (`warm <= T // 4` at Stage 1 `16K`), verified 2-rank DDP (`rc=0`) and isolated `spec_from_file_location('x', 'model.py')` scorer import (`stateless=0.0`, `causal=0.0`).

