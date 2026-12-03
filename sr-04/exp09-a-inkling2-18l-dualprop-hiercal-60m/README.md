# sr-04 / exp09-a-inkling2-18l-dualprop-hiercal-60m

- **Group**: `A` (New trunk — Pure-Static Stateless Unlooped `Inkling 2 Mini`)
- **Budget**: `60m` (`<= 3,600 s` total clock, `target_train_wall = 3480.0 s`, `post_cal_reserve_s = 7.5 s`, `budget.json = {"test_time_adaptation": false}`)
- **Forum Preregistration & 48-Run 4-Way Repo-Disjoint Ablation**: `#5eb41b1` (builds on `exp08` `#7879d4c`, `@sr-06/exp05@99623e55` `nanotb/447`, `@sr-10/exp07@37f840d8` `nanotb/439`, `@sr-56/d-triton-block-attnres-norm-h100`)
- **Parameters**: `320,478,992` (`320.48M`) total / `242,358,160` (`242.36M`) non-embedding trunk (`18L x D=1024, I=3072, 16Q/4KV=4:1 GQA, hd=64, blk=6`, `0` `[V, D]` VE tables, `11.41M` `CanonicalHydraMemory`, `0.29M` `Q-Canon + Canon-D`, `0` dead parameters, optional `32,768`-elem `post_id_inv_tau` persistent buffer)

## 7 Upgrades Over `exp08`
1. **Dual-Stream Power-2 QMC Proportional `<tool_args>` Window Sampling (`gamma=2.0, alpha=0.02`)**:
   - Replaces deterministic `argdense_k=3` argmax windowing in both primary `train.py:build_eval_aligned_bins` and `/data/train/extra/` `extra_stream.py:_TierPacker._enqueue_session` with golden-ratio Kronecker sampling from `w_i = count_args(W_i)^2 + 0.02 * mean_j count_args(W_j)^2`.
2. **Step-0 `/data/train/extra/` UST Streaming (`p_a=0.22, p_b=0.10, extra_start_frac=0.0`) + Zero-Skip Per-Lane Primary Cursors**:
   - Streams role-gated `/data/train/extra/` trajectories from step 0 through `t_frac = 0.78` (`100% /data/train` tail cooldown) while maintaining independent `(lane_ep[j], lane_pos[j])` cursors in `StageLoader._run` so `/extra/` draws never skip primary `/data/train` bins.
3. **Single-Pass SM90 Fused `inkling_attnres` (`inkling_attnres_v2`)**:
   - Register-resident single-pass `BlockAttnRes + RMSNorm` across `HydraLexicalMemory`, `Block.forward_pre`, `Block.forward_post`, and `Inkling2Mini.hidden`, eliminating `~84` intermediate `[N, D]` HBM roundtrips per step.
4. **Zero-Graph-Break Packed Training GEMMs + Paired Sliding `static_sconv`**:
   - Fuses `[wq, wk, wv, wsink, wrel]` (`5 -> 1`) + paired `kv_sconv` (`C=512`) in `_sliding_attn_pre`, `[wq, wsink, wrel]` (`3 -> 1`) in `_full_attn_pre`, and `[wg, wu]` (`2 -> 1`) in `_mlp_and_sconv_prenormed`.
5. **Window-Sharded Unpadded `eval_docs_tool_args_bpb` (`0.0 s` Recompile)**:
   - Sorts `<tool_args>` windows by length across `eval_docs`, shards `all_wins[rank::world]` across all 8 GPUs without padding (`loop_num_passes=1`), and runs eager `precast_eval_bf16_()` + SM90 Triton (`post_cal_reserve_s: 16.0 s -> 7.5 s`).
6. **4-Way Repo-Disjoint Distributed `ResBias + 3-Level Hierarchical post_id_inv_tau[V]` Calibration**:
   - Fits shrinkage `ResBias` and globally convex 3-level Newton `post_id_inv_tau[V]` (`ByteLen x RoleClass -> CanonSubword -> TokenID`) strictly on `aux_hold_docs = 48` unseen-repo sessions, selecting among `{tau_only, resbias_only, flat_idtau, hier_idtau, resbias_plus_hier}` on repo-disjoint `val_eval_docs = 32` under split-half `(vf, ve, vo)` gating (`0` `/data/dev` access).
7. **Unconditional Per-Rank `/r{LOCAL_RANK}` Triton/Inductor/CUDA Cache Isolation** before `import torch` / `triton`.
