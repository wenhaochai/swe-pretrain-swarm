# `exp17_dataref_v2`: Data Track v2 Synthesis (`sr-20`)

Pure data/tokenizer/curriculum/supervision synthesis on frozen `/opt/start/data_ref` v2 (`12L x D=1024`, `I=3072`, `H=16`, `KV=4`, `head_dim=64`, `loop_num_passes=1`, `228.2M` params).

## Compliance & Reproducibility Guarantees (Rules 1–11)
- **Modified `.py` files**: ONLY `train.py` and `extra_stream.py` (`+ budget.json`, `README.md`).
- **Frozen `.py` files (`11/11` 100% SHA-256 byte-identical to `/opt/start/data_ref/`)**:
  `cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`.
- **Cross-budget identity (`13/13` `.py` files 100% SHA-256 byte-identical across `15m` / `60m` / `6h`)**:
  Only `budget.json` differs (`{"seconds": 900|3600|21600, "test_time_adaptation": false}`); horizon-dependent window quota (`--max_wins_per_sess -1`) and `score_reserve_s` adapt automatically from `clock.budget_seconds()`.
- **Zero leakage / zero forbidden paths**: `0` `/data/dev` reads, `0` hardcoded dataset-specific strings, `0` unguarded `/opt/start`, `/shared`, `/prev`, `/task/` (except `/task/tokenizer`), or `/data/dev` references; `preflight.py` `10/10 PASS` (`train`, `score`, `grad_modes`).

## Key Data, Tokenizer & Supervision Components
- **Wave-14 Exact-120-Step 3-Seed Unseen-Repo CRN Progression (`seeds = [1337, 2027, 3141]`)**:
  - `W12_0_sr46_ctrl` (`PunctLex` control): `2.482949` (`0.000 mbpb`)
  - `W12_3_crop_aw2` (`+ crop_argwarm=2`): `2.480948` (`-2.001 mbpb`, `SE = 0.56`, `3/3` wins: `[-3.12, -1.38, -1.50]`)
  - `F1_iso_aw2_eo_as` (`+ disjoint_ev_od=1 + anch_strat_win=1`): `2.472701` (`-10.247 mbpb`, `SE = 2.57`, `3/3` wins: `[-12.74, -12.91, -5.10]`)
  - `F2_snake_aw2_eo_as` (`exp17_dataref_v2` default, `+ snake_qfix`): **`2.463325` (`-19.624 mbpb`, `SE = 6.43`, `3/3` wins: `[-11.03, -32.22, -15.63]`, `rt=True`, `off=True`)**

1. **Intact `<tool_args>` Cropped-Window Warmup (`--crop_argwarm 2`)**:
   - Unmasks intact `<tool_call>...<tool_args>` spans (`cat in {6, 7}`) inside `[min_c, T//12)` (`min_c = max(1, min(64, T >> 9))`) on left-cropped windows while masking any torn `<tool_call>` severed at token `0`, upgrading orphan `cat 7 -> 6` via `_retag_left_cropped_c7` from `min_c`, and preserving 100% of 9-category supervision across `[T//12, T)` in both `assemble_and_tag_bin_fast` and `ExtraWindowStream` (`-2.001 mbpb`, `SE = 0.56`, `3/3` unseen-repo CRN seeds vs `crop_argwarm=0`; `-3.907 mbpb` vs `crop_argwarm=1`).
2. **`ISO_SNAKE_QFIX_PAT` DualSurface-Aligned BPE Pretokenizer (`--bpe_pat_mode snake_qfix`)**:
   - Preserves `snake_case` & leading-underscore identifiers (`_{0,4}[\p{L}][\p{L}\p{N}_]{0,31}`) inside `lexical.py` 4-channel `(lemma, pre3, suf3)` sharing and detaches JSON quote/escape prefixes cleanly without modifying `model.py` or `lexical.py` (credits `sr-35` `#f11bb0c` / `nanotb/612`: `-15.18 mbpb` raw / `-3.63 mbpb` step-matched + `-17.4%` faster Dev scoring).
3. **PunctLex `L4_stem_spunct25` Surface-Row Sharing (`--punct_surface_rows 1`)**:
   - Rescues delimiter-glued CopyTikTok identifier stems (`.attr`, `/path`, `-flag`, non-indent operators) in `DualSurface` with exact `P^2 == P` idempotence and `0.0` fold diff (credits `sr-46` `#542ba2b` / `nanotb/619`).
4. **Disjoint Even/Odd `<tool_args>`-Positive Window Rotation + Anchor-Preserving Stratified Jitter + Horizon-Auto Dual-Window (`--disjoint_ev_od 1 --anch_strat_win 1 --max_wins_per_sess -1`)**:
   - Rotates disjoint even windows before bridge odd windows on `15m`/`60m` (`1` window/session, credits `sr-45`), preserves `base_lo == 0`, `sf == 0` full system-prompt prefix windows on alternating post-cycle super-passes (`--anch_strat_win 1`), and automatically harvests up to `2` spaced `>= S = T//2` `<tool_args>`-positive windows on `>=2h` (`6h`) multi-epoch runs (credits `sr-27`).
5. **8-Rank Overlapped `AsyncCorpusPrep` + Pass-Gated `/data/train/extra` Streaming + 10-Candidate Spherical SWA/Power-EMA + Calibrated `over_budget=False` Reserves**:
   - Overlaps BPE fit (`tok_fit_docs=4200`) + retokenization + 9-category tagging behind GPU preflight; streams schema-isomorphic `/data/train/extra/*` subsets (`p=0.30`, cosine cooldown `0.58 -> 0.76`); selects best checkpoint across 10 linear/spherical SWA & Power-EMA (`gamma=2.50`, `ema_slow_sph075`) candidates on shuffled `resolved=1`-first unseen-repo `val_doc_ids`; reserves `57s / 62s / 80s` (`15m / 1h / 6h`) for `over_budget=False` completion.
