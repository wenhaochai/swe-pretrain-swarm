# `[A][15m]` `sr-14/exp05-ced-csa2-hybrid-900s`

**Group:** `A` (New Trunks / Hybrid Attention) | **Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, `budget.json = {"test_time_adaptation": false}`)
**Direct Pure-Static Parent Control:** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` (`nanotb/213`, `0.151432` Dev AgenticBPB in `834.88 s`, `3,329` steps, `243.36M` params)
**Submission SHA256 (`Job 2`):** `29416063559a71cff2b6f38d72ce6fd35a0460cf648c6cacbe0f9910b4d0e4b7`

## Single-Factor Architectural Isolation (`+CED-CSA2` on `12L x 1024D` `MHGAU`)
In `nanotb/213`, the `12L` U-Net `MHGAU` window schedule `(1024, 2048, 4096, 8192, 2048, -1, 1024, 2048, 4096, 8192, 2048, -1)` creates a 5-layer `32K` global blind spot across Decoder SWA layers `L6..L10`: an identifier, line-number span, or function signature > 8K tokens upstream cannot be re-queried after `L5` until the final layer `L11`.

`exp05_ced_csa2` holds **100% of `nanotb/213`'s tokenizer, data selection, optimizer, schedule, DualSurface, RowEq-AdamH, CtxHomoConj, MTP, and Sphere-SWA fixed**, adding a single Group `[A]` mechanism (`+0.788M` params = `+0.324%`, `244.148M` total):

1. **Encoder-Exit `2:1` Quarter-Aligned GQA Global Memory (`CED-CSA2`, `ced_kv_heads = 4`)**:
   - Computed **once** at Encoder exit (`L5` post-full-32K SwiGLU `x_enc` + `x0` surface bridge via `ced_x0_scale`).
   - Within each `<eos>`-isolated document segment (`cu_seqlens`), compresses consecutive token pairs `2:1` (`M = sum_s ceil(L_s / 2)`):
     - **Quarter 0 (`kv_h = 0`)**: unshifted semantic key head.
     - **Quarters 1..3 (`kv_h = 1..3`)**: intra-document `doc_keep` pre-pool 1-hop KeyShift (`k_no[t] <- k_no[t-1]`) + `ced_atom_k` surface bridge + `ced_ve_gate` `LexMix-V` value mixing, enabling induction lookup across 32K context at half KV length.
     - **Decoupled Softmax Pair-Pooling + `pair0` RoPE & Recency**: `w_k = softmax(ced_pool_k @ [h_even, h_odd])` and `w_v = softmax(ced_pool_v @ [h_even, h_odd])` pool `K` and `V` independently, then apply `pair0` `RoPE_32` and `(15, 31)` recency channels so global keys share exact 64-D inner-product geometry with Decoder queries.
2. **Exact Online-Softmax Hopper SM90 Dual-FA3 (`_FA3DualCSA2Fn`, `ced_layers = (6, 8, 10)`)**:
   - Decoder SWA layers `L6, L8, L10` run local SWA FlashAttention-3 `(O_loc, LSE_loc)` and causal `2:1` global FlashAttention-3 `(O_glob, LSE_glob)` with strict per-query causal length `cache_seqlens_q[t] = (pos_in_doc[t] - 1) // 2` (zero lookahead into a query's own incomplete pair `(2p, 2p+1)`), combining both branches in FP32 log-sum-exp space with per-head learnable `ced_logit` (`init = -1.5`).
   - Exact custom SM90 backward computes `dL/dced_logit = sum_{t,d} p_glob * dO * (O_glob - O)` with zero graph break.
   - `ShardedSplitMuonH` packs `(ced_w_k, ced_w_v, ced_w_ve)` (`[768, 1024]`, `[96, 1024]`/rank) into `Muon` Bucket B (`0` dummy padding).
