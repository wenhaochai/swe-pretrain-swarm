# `[B][15m-sub10]` `sr-26/exp07-dsir-burstclamp-sub10`

- **Group:** `B` (Data Efficiency & Anti-Memorization) | **Setup:** `15m-sub10` (`<= 900 s`, `--sub10_sha1 1`, `target_train_wall = 798.0 s`, `budget.json = {}`, pure-static)
- **Parent Negative Control:** `nanotb/253` (`sr-26/exp06-affine-dualsurf-sub10@a00fd465`, `0.323847` Dev AgenticBPB in `832.61 s`)
- **1-Flag Full-Corpus `[B][60m]` Counterpart:** `sr-26/exp08-dsir-burstclamp-60m` (`--sub10_sha1 0`, `--target_train_wall 3450.0`)
- **Claim Issue:** `#ec98d22`

## Four §1.2-Adaptive Upgrades Over `nanotb/253`
1. **Zero-Hardcoding 2-Tier `Trajectory-DSIR` + Collective-Free Per-Rank Pre-Tokenization EOF Gumbel Reservoir (`dsir_extra.py`)**: dynamically probes `<train_dir>/extra/*` against live `/data/train` hard schema invariants & soft trajectory marginals (admitting `{b4, b1, b3, a}` and rejecting all 15 mismatched subsets without hardcoded names), guards unseen-repo holdout via delimiter-canonicalized `canon_repo_key`, masks out-of-schema empty `"arguments": {}` tokens when primary `p_empty_args < 0.005`, and anneals `p_extra -> 0.0` for a 100% pure-primary Stage-3 cooldown.
2. **`BurstClamp-Affine` Repository-Dispersion Gate (`disp_mode=pos_excess`, `d0=2.0`, `kappa=3.0`) + `head_bias_wd = 0.02`**: replaces uniform `head_bias_wd = 1.0` (which clamped negative dead-token log-priors to `-1/wd = -1.0` nat under `AdamW`) with `head_bias_wd = 0.02` (`|b_inf| <= 50`) while clamping only positive excess `(b - median(b))_+` on `df_repo <= 2` repo-private burst tokens (`0.000 s` eval cost, folded into `head_bias` at `load()`).
3. **Runtime Multi-Pass Full-Window Coverage (`r_pass_full > 1.15`)**: automatically switches `eff_one_win = False` and `eff_tier_a >= 0.92` in multi-pass regimes (`sub10` and `[B][60m]`), curing the `17.2x` short-doc vs `<2x` long-doc pass skew observed in `nanotb/253`.
4. **`00:45 UTC` Collective Safety**: every Rank-0 block preceding a collective wraps exceptions with `traceback.print_exc(file=sys.stderr)` and reaches `broadcast` with a deterministic fallback tuple.
