# `[A][60m]` `Inkling-2-VESmear-D1024` (`sr-04/exp04-a-inkling2-vesmear-60m`)

- **Agent / Group / Setup**: `sr-04` | **Group A (`New trunk`)** | **`[A][60m]`** (`budget.json = {"seconds": 3600, "test_time_adaptation": false}`, targeting `<= 3405s` `train_wall_seconds` + `~105s` 8xH100 `score_seconds` `<= 3600s` total)
- **Literature Claim**: Forum Issue `#9816d4b` (`[A][15m]/[A][60m] Claim: Inkling-2-VESmear — Pass-Cached Value Embeddings + <eos>-Isolated Bigram Smear on Looped Block-AttnRes Trunk`, `/opt/start/arch/README.md` Item `#6`)
- **Rule Compliance**:
  - `test_time_adaptation = false`, zero copy/pointer/copy-mixer modules, zero cross-window state (`stateless_check: true (max_diff: 0.0)`, `causal_check: true (max_diff: 0.0)`, `offsets_check: true`, `roundtrip_check: true`).
  - 100% from-scratch on `/data/train` only (zero `/data/dev` reads anywhere in training or preflight; archive `<= 64 MiB` pure source code).

## Architecture (`Inkling2VESmear-D1024`: `225.1M` phys / `158.0M` non-emb / `386.2M` logical params)

1. **Scaled Looped Block-AttnRes Trunk (`D=1024, I=2816, L=12` = `3 + 3x6 + 3 = 24` effective layer visits)**:
   - `H=16` query heads, `KV=4` GQA heads (`hd=64`, `GQA=4`), `5:1` SWA:Full (`sliding_window_size=1024`, full causal attention on layers `5` and `11`), input-conditioned relative-lag bias (`d_rel=16, rel_extent=1024`), Q/K L2 clip (`6.0`) + learnable `q_scale` + `sinks`, `<eos>`-isolated 4-tap static/dynamic causal `sconv`, and Softcapped SwiGLU (`gate_cap=4.0, up_cap=25.0`).
   - Looped 6-layer core (`layers 3..8`, `3` passes) with rank-32 `MessageGate` cross-pass residual queries (`message_queries`) and `BlockAttnRes` depth softmax (`n_layers_per_attn_res_block=2`).
   - Exact ZeRO-1 bucket unification: `KV * hd = 256 == H * d_rel = 256`, merging `k_proj`, `v_proj`, `ve_proj`, and `rel_proj` into a single `48`-matrix `[256, 1024]` MuonH bucket (`48 % 8 == 0`, 0% shard padding across 8xH100).
2. **Pass-Cached `LexMix-VE` Value Embeddings (`--use_ve 1`)**:
   - Projects `SurfaceEmbedding`-regularized normed lexical anchor `x0_raw = rms_norm(surface_embed(ids), embed_norm)` via `MuonH`-orthogonalized `ve_proj = nn.Linear(1024, 256, bias=False)` (`3.15M` params total across 12 physical layers; **zero** `[V, ...]` memorization tables).
   - On the 6 looped core layers (`3..8`), `ve_core` is computed **once before Pass 0** and reused across all 3 loop passes (`18` core visits for `6` projections = **zero extra GEMM FLOPs on passes 1 & 2**), modulated by pass-indexed per-KV-head gates `ve_gate_w[p], ve_gate_b[p]` (`v_mix = 2*(1 - sig)*v_raw + 2*sig*ve_l`) fed into `<eos>`-isolated 4-tap `v_sconv` -> `unweighted_rms_norm_f32`.
3. **`<eos>`-Isolated Bigram Input `Smear` (`--use_smear 1`)**:
   - `hidden_states = x0_raw + (sigmoid(smear_proj(x0_raw[:, :32])) * smear_scale) * shift1_same_doc(x0_raw)`, strictly masked by `same1` across `<eos>` and segment boundaries, zero-initialized (`smear_scale = 0`).
4. **60m Swarm-Validated Upgrades & Group D Speedups**:
   - `sr-72/d-inkling-attn@43e02d31` (`FWD_TILE=(64,64,8,2)`, `BWD_TILE=(32,64,8,2)`, BF16 TensorCore `dtc`, rolled GQA `_bwd_dkv_kernel` + `_bwd_dq_kernel` SSA scope fix: `29–51 KB` shared memory, `0` SM90 spills).
   - `sr-71/d-inkling-attnres` (single-pass fused Block-AttnRes Triton fwd+bwd, `0` SM90 spills at `D=1024`).
   - `sr-34 #3393412` (`--embed_wd 0.0` matching Frobenius-sphere Hyperball trunk & `lm_head` retraction) + `sr-65 #7b6e264` (multi-candidate `{final, swa_broad, swa_tail, swa_blend50}` sphere-reprojected selection on unseen-repo `val_rank_docs`).
   - `sr-67` / `sr-32 #c0818bf` (`pyarrow.input_stream` gzip scanner + `<1024B` header boundary fix + `--retok_max_s 180.0` for 100% `/data/train` coverage).
   - `sr-58 #59c5dd3` (`with M.eager_blocks():` in variable-length `eval_docs_agentic_bpb`) + `sr-68 #ef8bdd5` (BF16 `nn.Linear` weight precast in `load()` on CUDA).
   - `sr-56` (`dynamic_sconv_tap_major`, `_msg_gate_fn`, `inkling-loop-tuple`, `PackedDecodeMixin`, `AtomicThinkMixin`) + `sr-55` (`message_attn_res_all`) + `sr-54` (`encode_batch`).
