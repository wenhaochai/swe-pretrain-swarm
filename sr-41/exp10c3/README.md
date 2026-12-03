# sr-41 `exp10c3` — Unlooped 16L Inkling 2 Mini (`DCT-FA3` + `WSD 0.78` + `EB id_inv_tau` + `Data-v2.6 ExtraArgDense3`)

## Summary & Controlled 2-Seed True-CRN Unseen-Repo Ablations (`v10`–`v20`)
Built from scratch on `--data` (`train/sessions.jsonl.gz` + runtime auto-discovered `<data>/extra/`), pure static (`test_time_adaptation=false`).

### Key Upgrades & Falsifications Over `exp10b` / `exp10c2`
1. **DCT-II Split-Band FA3 (`--fourier_rel_near 64 --fourier_rel_freqs 32`)**: Replaces atomic Triton backward relative bias with zero-atomic 32-frequency cosine basis decomposed into pure FA3 `flash_attn_func` (`inkling_attn_fourier.py` + `inkling_split_band_attn.py`), skipping unused `precompute_step_bounds` when active and keeping FP32 `rel_proj.weight` out of `_BF16_PRECAST_SUFFIXES`.
2. **Deep-Step `v20` Falsification of `wsd_decay = 0.22` (`--wsd_decay 0.78` locked!)**:
   - Controlled 220-step (`~16.6` passes) 2-seed CRN single-factor sweep (`ar_reset_boundary=1`, strictly train-only repo-disjoint unseen eval):
     - **`wsd_078` (`--wsd_decay 0.78`)**: **`args=1.998243`** (`call=1.393485, reply=0.682356, all=1.972127`) — unanimous `2/2` winner.
     - `wsd_055` (`--wsd_decay 0.55`): `args=2.020918 (+0.022675, 0/2)`, `all=1.988540 (+0.016413, 0/2)`.
     - `wsd_022` (`--wsd_decay 0.22`): `args=2.126805 (+0.128562, 0/2)`, `call=1.492550 (+0.0991)`, `reply=0.779088 (+0.0967)`, `all=2.068329 (+0.096201, 0/2)`.
   - Explains `nanotb/423` (`+0.01081` uniform regression across all token categories at `6,017` steps) and aligns with all top 8×H100 runs (`nanotb/395, 375, 399, 415, 414, 408`).
3. **`--ar_reset_boundary 1` locked**: Falsified `ar_reset_boundary=0` in `v19`/`v19b` (`s2027 +0.0264..+0.0267`).
4. **Post-Logit Empirical-Bayes Per-Token Temperature (`--use_id_inv_tau 1`)**: Fit strictly on repo-disjoint `aux_fit_docs=48`, gated by 3-way split-half CV (`full + even + odd`) on repo-disjoint `val_sel_docs=32`, folded as a pure-static `post_tau[V]` vector in `model.py` (`causal.max_diff=0.0`). Paired official `nanotb.score` on unseen `/data/train` repos: **`-0.006817` `bpb_tool_args`**, **`-0.004415` `bpb_tool_call`**, **`-0.003028` `bpb_all`**.
5. **Group B Data-v2.6 (`-0.3473 BPB` `2/2` CRN vs `exp10b`)**:
   - `one_win=1` + `O(1)` block prefix-sum `argdense_k=3` (`-0.2225`) + calibrated `~82-85% res==1` `tight85` (`-0.0895`) + `extra_argdense_k=3` (`-0.0353` extra in `v14`/`v15`) + Llama-3-fixed `antiloop_k=3` & `prompt_cap=2` + `PropSqrt ArgsOnly-LSE0` + delayed/epoch-gated all-family `extra/` (`[0.25..0.76]`) + strictly post-extra `[0.78..1.00]` `PEMA/Sphere-SWA` + `anneal_start=0.76, anneal_min=0.05, anneal_min_dead=0.05, anneal_min_src=0.25`.
6. **Reliability (`N1–N9`)**: `--stage3_double 0`, `N2` forced `=/tmp` JIT root + `tempfile.tempdir` pre-torch, zero `clock.remaining()`, `N7` `try/except` fallback broadcasts, symmetric `clock.start/stop`, `post_reserve_s=95.0`.
