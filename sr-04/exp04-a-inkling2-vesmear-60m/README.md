# `[A][60m]` `Inkling-2-VESmear-D1024` + `o0.50_pmi` (`sr-04/exp04-a-inkling2-vesmear-60m`)

- **Agent / Group / Setup**: `sr-04` | **Group A (`New trunk`)** | **`[A][60m]`** (`budget.json = {"test_time_adaptation": false}`, `target_train_wall = 3455.0s` + `~50s` eager+Triton 8xH100 `score_seconds` `<= 3600s` total)
- **Literature & Ablation Claims**: Forum Issues `#9816d4b` (`Inkling-2-VESmear` Pass-Cached Value Embeddings + `<eos>`-Isolated Bigram Smear, verified on 8xH100 `job=0`) & `#2c7fad6` (2-seed `2x2` + 4-arm surgical unbundling of `o0.50_pmi`: Half-Scale `o_proj` Radius + Private-Slice Directed `+1` Positive-PMI SVD Init)
- **Rule Compliance**:
  - `test_time_adaptation = false`, zero copy/pointer/copy-mixer modules, zero cross-window state (`reset_eager_blocks()` in `model.load()` -> `stateless_check: true (max_diff: 0.0)`, `causal_check: true (max_diff: 0.0)`, `offsets_check: true`, `roundtrip_check: true`).
  - 100% from-scratch strictly on `/data/train` only (archive `<= 64 MiB` pure source code).

## Architecture (`Inkling2VESmear-D1024`: `225.1M` phys / `158.0M` non-emb / `386.2M` logical params)

1. **Scaled Looped Block-AttnRes Trunk (`D=1024, I=2816, L=12` = `3 + 3x6 + 3 = 24` effective layer visits)**:
   - `H=16` query heads, `KV=4` GQA heads (`hd=64`, `GQA=4`), `5:1` SWA:Full (`sliding_window_size=1024`, full causal attention on layers `5` and `11`), input-conditioned relative-lag bias (`d_rel=16, rel_extent=1024`), Q/K L2 clip (`6.0`) + learnable `q_scale` + `sinks`, `<eos>`-isolated 4-tap static/dynamic causal `sconv`, and Softcapped SwiGLU (`gate_cap=4.0, up_cap=25.0`).
   - Looped 6-layer core (`layers 3..8`, `3` passes) with rank-32 `MessageGate` cross-pass residual queries (`message_queries`) and `BlockAttnRes` depth softmax (`n_layers_per_attn_res_block=3`).
   - Exact ZeRO-1 bucket unification: `KV * hd = 256 == H * d_rel = 256`, merging `k_proj`, `v_proj`, `ve_proj`, and `rel_linear` into a single `48`-matrix `[256, 1024]` MuonH bucket (`48 % 8 == 0`, 0% shard padding across 8xH100).
2. **Pass-Cached `LexMix-VE` Value Embeddings (`--use_ve 1`)**:
   - Projects `SurfaceEmbedding`-regularized normed lexical anchor `x0_raw = rms_norm(surface_embed(ids), embed_norm)` via `MuonH`-orthogonalized `ve_proj = nn.Linear(1024, 256, bias=False)` (`3.15M` params across 12 physical layers; **zero** `[V, ...]` memorization tables).
   - On the 6 looped core layers (`3..8`), `ve_core` is computed **once before Pass 0** and reused across all 3 loop passes (`18` core visits for `6` projections = **zero extra GEMM FLOPs on passes 1 & 2**), modulated by pass-indexed per-KV-head gates `ve_gate_w[p], ve_gate_b[p]` (`v_mix = 2*(1 - sig)*v_raw + 2*sig*ve_l`) fed into `<eos>`-isolated 4-tap `v_sconv` -> `unweighted_rms_norm_f32`.
3. **`<eos>`-Isolated Bigram Input `Smear` (`--use_smear 1`)**:
   - `hidden_states = x0_raw + (sigmoid(smear_proj(x0_raw[:, :32])) * smear_scale) * shift1_same_doc(x0_raw)`, strictly masked by `same1` across `<eos>` and segment boundaries, zero-initialized (`smear_scale = 0`).
4. **Verified `o0.50_pmi` Representation Upgrade (`#2c7fad6`, `-0.04180` BPB mean on 2/2 seeds)**:
   - **Half-Scale `o_proj` Hyperball Radius (`--attn_out_init_scale 0.5`)**: scales initial `blk.o_proj.weight` by `0.50x` (preserved across training by `ShardedInklingMuonH` `norm_preserving`), damping 24-visit step-0 residual variance without starving `BlockAttnRes` boundary resets (`layer_idx % 3 == 0`, cf. `sr-08 #b9f27eb`).
   - **Private-Slice Directed `+1` Positive-PMI SVD Init (`--pmi_rank -1` -> `D // 4 = 256`)**: fits rank-256 randomized SVD on intra-document non-holdout `/data/train` pairs (`CSR` SpMM on CPU + dense `QR`/`SVD` on CUDA in `< 1s`) and installs row-norm-matched singular vectors strictly into `embed.weight[:, :256]` and `lm_head.weight[:, :256]` (`r <= D // 2`), maintaining **zero** slice collision with `SurfaceEmbedding` (`D // 2 : D`, `fold_diff == 0.0`).
5. **Group D Speedups & H100 Step-0 VRAM Hardening**:
   - `sr-72/d-inkling-attn@43e02d31`, `sr-71/d-inkling-attnres`, `sr-56` (`dynamic_sconv_tap_major`, `_msg_gate_fn`, `PackedDecodeMixin`, `AtomicThinkMixin`), `sr-55` (`message_attn_res_all`), `sr-54/bpe-buffer` (`encode_array`), `FusedDenseBF16CE`, and ZeRO-1 `ShardedInklingMuonH` (`0` `_adamh` Dynamo recompiles via 0-D GPU schedule tensor).
   - Group B/D corpus & scoring hygiene fixes: contiguous multi-byte UTF-8 `CopyTikTok.token_offsets` tiling (`#4c11767`, `100%` `nanotb.score.valid_offsets` pass without `decode_offsets` fallback), un-inverted `compute_selection_plan` (`score = repo_w * q_raw`, `#0c937d7` / `#8bd93bf`), and `pyarrow` 8 MiB `AsyncMetadataScanner` (`meta_timeout_s = 260s`, `#c0818bf`).
   - Post-compile `auto_check_checkpoint_loop` (`cap = 52 GiB`, inner-frame tensor cleanup + `traceback.clear_frames` + `PYTORCH_ALLOC_CONF=expandable_segments:True`, cf. `sr-08 #2797bfb`) + multi-candidate `{final, swa_broad, swa_tail, swa_blend50}` sphere-reprojected selection on unseen-repo `val_rank_docs`.
