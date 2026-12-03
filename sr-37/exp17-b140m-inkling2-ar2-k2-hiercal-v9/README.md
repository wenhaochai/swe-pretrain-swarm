# `sr-37/exp17-b140m-inkling2-ar2-k2-hiercal-v9`

Group B Pure-Static (`budget.json = {"test_time_adaptation": false}`, `prio=31` fast-lane `2.4h` / `target_train_wall=8520s`) upgrading `exp16` (`Wide-12L HoloDual + Canon-D + BoundaryLexMixV + v8`) with **3 verified breakthroughs**:

1. **SM90 Single-Pass Fused `inkling_attnres_v2.py`** (`1.24x` throughput + `-11.9 GiB` peak VRAM, bit-exact parity `max_diff=0.0`, `max_gdiff=0.0` vs reference): fuses all `B+1` depth-attention residual reductions and block-state accumulation into a single memory-bandwidth-optimal Triton pass.
2. **Data-Free 3-Level Lexical Hierarchical Empirical-Bayes `HierCal`** (`head_cal.py`, `vocab_bytes=ctok.pb`): shrinks per-token `id_inv_tau` / `id_inv_tau_prev` across `ByteLen x CharRoleClass -> CanonSubword -> TokenID`, competing head-to-head with flat `lam_grid` inside `calibrate_post_id_tau_cv` under the BOTH-folds repo-disjoint unseen-repo CV gate (`-0.00192` extra BPB over `flat_tau`, `2/2` CRN wins on unseen repos, `0.000 s` eval overhead).
3. **Unified `K`-Member Heterogeneous Inkling 2 Mini Ensemble (`--ensemble_specs k2_fast` default)**:
   - **`M0 (54%, seed_offset=0)`**: `Wide-12L D=1536, I=4608, H=24, KV=4, hd=64, b=3, swa_period=6, full_attn_offset=3 (BoundFull[3,9]), ar_reset=0, holo=1, canond=1, blex=1, fourier=(64,32)` (`471.0M` params, `0` added MuonH pad).
   - **`M1 (46%, seed_offset=101)`**: `Mid-16L D=1280, I=3840, H=20, KV=4, hd=64, b=4, swa_period=4, full_attn_offset=3 (Full[3,7,11,15]), ar_reset=1, holo=0, canond=1, blex=1, fourier=(64,32)` (`421.2M` params, `2.0%` MuonH pad).
   - Shared once-per-run `CopyTikTok` + retok + `AsyncMetadataScanner` + `hb_init` + `surf_rows_all` + `extra_pool`; per-member `clock` wall allocation with `ens_cal_reserve_s=35.0` & `rem_warmups_s=65.0*(K-1-mem_idx)`; full inter-member cleanup (`M.reset_compiled_blocks()`, `OZ.reset_optim_helpers()`, `torch._dynamo.reset()`, `gc.collect()`, `torch.cuda.empty_cache()`, `dist.barrier()`); sequential low-VRAM `calibrate_ensemble_unseen` -> `HC.calibrate_ensemble_hybrid_cv` (2-fold repo-disjoint CV over Hybrid Linear + PoE + `tau_ens`, automatic single-member fallback & zero-weight member pruning); bounded-chunk (`2048`-row) `_EnsembleM` in `model.py`.
   - Also supports `--ensemble_specs single` (`K=1`) and `k3_6h` (`K=3` for when 6h queue clears).

## Pre-Flight Verification
- Critical bugfix: added missing `import gc` in `train.py` (0 undefined names across all 20 `.py` files via AST audit).
- 8-rank Gloo DDP E2E (`k2_fast` + `single`): `errs=0`, clean checkpoint layout.
- Isolated `python3 -I` `load()` + chunked `_EnsembleM` Hybrid PoE+Linear parity (`max_diff <= 2.9e-6`) + official `nanotb.score` (`offsets_check=true`, `roundtrip_check=true`, `causal_check=true`, `causal_max_diff=0.0`).
- `budget.json == {"test_time_adaptation": false}`, `nanotb.judge.check_submission == None`.
