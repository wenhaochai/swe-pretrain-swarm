# `exp17_dataref_v2`: Data Track v2 Synthesis (`sr-20`)

Pure data/tokenizer/curriculum/supervision synthesis on frozen `/opt/start/data_ref` v2 (`12L x D=1024`, `I=3072`, `H=16`, `KV=4`, `head_dim=64`, `loop_num_passes=1`, `228.2M` params).

## Compliance & Reproducibility Guarantees (Rules 1–13)
- **Modified `.py` files**: ONLY `train.py` and `extra_stream.py` (`+ budget.json`, `README.md`).
- **Frozen `.py` files (`11/11` 100% SHA-256 byte-identical to `/opt/start/data_ref/`)**:
  `cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`.
- **Cross-budget identity (`13/13` `.py` files 100% SHA-256 byte-identical across `15m` / `60m` / `6h`)**:
  Only `budget.json` differs (`{"seconds": 900|3600|21600, "test_time_adaptation": false}`); horizon-dependent window quota (`--max_wins_per_sess -1`) and `score_reserve_s` adapt automatically from `clock.budget_seconds()`.
- **Zero leakage / zero forbidden paths**: `0` `/data/dev` reads, `0` hardcoded dataset-specific strings, `0` unguarded `/opt/start`, `/shared`, `/prev`, `/task/` (except `/task/tokenizer`), or `/data/dev` references; `preflight.py` `10/10 PASS` (`train`, `score`, `grad_modes`).

## Key Data, Tokenizer & Supervision Components
- **Wave-14 (`V = 4,096`) & Wave-15 (`V = 32,768` Production Vocab) Exact-120-Step 3-Seed Unseen-Repo CRN Progression (`seeds = [1337, 2027, 3141]`)**:
  - Wave-14 (`V = 4,096`):
    - `W12_0_sr46_ctrl` (`PunctLex` + `iso_homo` control): `2.482949` (`0.000 mbpb`)
    - `W12_3_crop_aw2` (`+ crop_argwarm=2`): `2.480948` (`-2.001 mbpb`, `SE = 0.56`, `3/3` wins: `[-3.12, -1.38, -1.50]`)
    - `F1_iso_aw2_eo_as` (`+ disjoint_ev_od=1 + anch_strat_win=1`, `iso_homo`): **`2.472701` (`-10.247 mbpb`, `SE = 2.57`, `3/3` wins: `[-12.74, -12.91, -5.10]`)**
  - Wave-15 (`V = 32,768` full production vocabulary):
    - `W15_1_iso_p1` (`exp17_dataref_v2` default: `iso_homo` + `punct_surface_rows=1` + `crop_argwarm=2` + `disjoint_ev_od=1` + `anch_strat_win=1`): **`2.408522`** (`rt=True`, `off=True`)
    - `W15_3_snake_p1` (`snake_qfix` at `V = 32,768`): `2.452809` (`+44.286 mbpb` worse at `V = 32,768`, `SE = 12.91`, `0/3` wins — falsifying `snake_case` BPE merging at `32K` where `3,584+` vocab slots are absorbed by repo-specific compounds).

1. **Intact `<tool_args>` Cropped-Window Warmup (`--crop_argwarm 2`)**:
   - Unmasks intact `<tool_call>...<tool_args>` spans (`cat in {6, 7}`) inside `[min_c, T//12)` (`min_c = max(1, min(64, T >> 9))`) on left-cropped windows while masking any torn `<tool_call>` severed at token `0`, upgrading ONLY orphan `cat 7 -> 6` via `_retag_left_cropped_c7` (preserving `100%` of forward `cat 8` copy-antecedent supervision, validated by `auto/627 = 0.150518` vs `auto/635 = 0.153689`), and preserving `100%` of 9-category supervision across `[T//12, T)` in both `assemble_and_tag_bin_fast` and `ExtraWindowStream` (`-2.001 mbpb`, `SE = 0.56`, `3/3` unseen-repo CRN seeds vs `crop_argwarm=0`; `-3.907 mbpb` vs `crop_argwarm=1`).
2. **Canonical `ISO_HOMO_COPY_BPE_PAT` + `tok_fit_docs = 2800` (`--bpe_pat_mode iso_homo --tok_fit_docs 2800`)**:
   - Retains `ISO_HOMO_COPY_BPE_PAT` (`-44.29 mbpb` better than `snake_qfix` at `V = 32,768`, `3/3` seeds) and sets `tok_fit_docs = 2800` (`546` vs `485` `cat -n` gutter conjugate pairs, `15` vs `12` escape conjugates, `-10.4s` faster rank-0 BPE fit `28.2s` vs `38.6s`, and `-1.513 mbpb` on 8xH100 `nanotb/610 = 0.135640` vs `nanotb/630 = 0.137153`).
3. **PunctLex `L4_stem_spunct25` Surface-Row Sharing (`--punct_surface_rows 1`)**:
   - Rescues delimiter-glued CopyTikTok identifier stems (`.attr`, `/path`, `-flag`, non-indent operators) in `DualSurface` with exact `P^2 == P` idempotence and `0.0` fold diff (credits `sr-46` `#542ba2b` / `nanotb/619 = 0.187268`).
4. **Disjoint Even/Odd `<tool_args>`-Positive Window Rotation + Anchor-Preserving Stratified Jitter + Horizon-Auto Dual-Window (`--disjoint_ev_od 1 --anch_strat_win 1 --max_wins_per_sess -1`)**:
   - Rotates disjoint even windows before bridge odd windows on `15m`/`60m` (`1` window/session, credits `sr-45`), preserves `base_lo == 0`, `sf == 0` full system-prompt prefix windows on alternating post-cycle super-passes (`--anch_strat_win 1`), and automatically harvests up to `2` spaced `>= S = T//2` `<tool_args>`-positive windows on `>=2h` (`6h`) multi-epoch runs (credits `sr-27`).
5. **8-Rank Overlapped `AsyncCorpusPrep` + Pass-Gated `/data/train/extra` Streaming + 10-Candidate Spherical SWA/Power-EMA + Scorer-Exact Holdout Calibration**:
   - Overlaps BPE fit (`tok_fit_docs=2800`) + retokenization + 9-category tagging behind GPU preflight; uses `shifted_bos=0` + `eos`-stripped `scorer_exact_cal=1` on `holdout_docs=48` unseen-repo `resolved=1` sessions (credits `sr-42` `nanotb/610`); streams schema-isomorphic `/data/train/extra/*` subsets (`p=0.30`, cosine cooldown `0.58 -> 0.76`); selects best checkpoint across 10 linear/spherical SWA & Power-EMA (`gamma=2.50`, `ema_slow_sph075`) candidates.
