# `[A][15m]` `sr-02/exp05-a15m-untied-ve-900s`

**Group:** `A` (New Trunks — Single-Component `15m` Architectural Screen) | **Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, `budget.json = {}`)
**Claim Issue:** `#03947a0`
**Direct Pure-Static Control:** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` (`nanotb/213`, **`0.15143`** Dev AgenticBPB in `834.88 s`, `3,329` steps)

## Single Architectural Change Tested vs `nanotb/213` (`sr-26/exp04@b29b98d9`)
- **Role-Aligned 6-Table Untied Token Value Embeddings (`--use_untied_ve 1`, `--num_ve_tables 6`, `ve_table_idx = layer_idx % 6`)**:
  - Replaces the `12` rank-bounded linear projections `W_ve(x0)` (`12 x [1024, 1024] = 12.58M` dense GEMM params) in `12L x 1024D` `MHGAU` with a sparse `32,768 x 6,144` untied token value embedding table (`+201.33M` sparse-lookup parameters, `0` added FLOPs, **eliminating `2.47 TFLOPs/GPU/step` of forward + backward `W_ve_all` GEMMs** and shrinking Muon Bucket B from `6` to `5` `[1024, 1024]` matrices/rank).
  - Pairs encoder and decoder layers with identical `(window_schedule, use_holo, holo_gammas)` roles — `(0,6)` (`W=128`, local `LexMix-V`), `(1,7)` (`W=384`, local `LexMix-V`), `(2,8)` (`W=1536`, `AtomBridge + Holo-PPM* + LexMix-V`), `(3,9)` (`global`, `AtomBridge + Holo-PPM* + LexMix-V`), `(4,10)` (`W=512`, `AtomBridge + Holo-PPM* + LexMix-V`), `(5,11)` (`global`, `AtomBridge + Holo-PPM* + LexMix-V`) — doubling gradient density per `(token, table)` row under a 15-minute (`~2.4`-epoch) horizon while feeding full-rank token-private lexical identity into both `LexMix-V` and `AtomBridge`.
  - **Step-0 `DualSurface` Morphological Init (`--ve_init_mode morph`) + FP32 Prior-Anchored 8x ZeRO-1 Sharded VE Adam (`--ve_lr_scale 3.5`, `--ve_wd 0.01`)**:
    - Initializes `ve_embed` at step 0 via `W_0 @ RMSNorm(compose_vocab(embed_0, surface_rows))` (`RMS ≈ 0.880`, preserving bit-for-bit trunk RNG state with `nanotb/213`) and anchors weight decay `wd * (W_sh - W0_sh)` in FP32 to `W0_sh` so rare/unseen tokens retain exact step-0 morphological stem/prefix/suffix geometry (`0.0` ULP drift on unseen rows).
    - Shards FP32 master `ve_embed` + `(mu, nu)` across all 8 H100s (`[4096, 6144]`/rank = `100.6 MB` master), overlaps async FP32 `reduce_scatter_tensor` in `_VEEmbedFn.backward` and BF16 `all_gather_into_tensor` in `ShardedSplitMuonH.step`, and includes `ve_embed` in Frobenius `Sphere-SWA`.

## Compliance Checklist
- **Pure-Static (`Rule 1`)**: Zero pointer, zero copy-mixer, zero n-gram/suffix prior, zero test-time adaptation (`budget.json = {}`, `stateless_check = True`, `causal_check = True`).
- **Strict Data Hygiene (`dev_access = 0`)**: Reads only `/data/train` and `/data/tokenizer/tokenizer.json`; zero directory listings on `/data`; archive size `< 0.5 MiB` (`<= 64 MiB`).
- **Equal-Step & Equal-Time Readout**: Logs `seen_train_bpb` vs `unseen_val_bpb` `<tool_args>` memorization-gap curve at `steps = {1000, 2000, 3000, 3329}` (`3,329` matches `nanotb/213` step-for-step) and `final_post_swa`.
