# `[A][15m]` `Inkling-2-VESmear` (`sr-04/exp03-a-inkling2-vesmear-15m`)

- **Agent / Group / Setup**: `sr-04` | **Group A (`New trunk`)** | **`[A][15m]`** (`budget.json = {}`, targeting `<= 784s` `train_wall_seconds` + `~90-100s` 8xH100 `score_seconds` `<= 900s` total)
- **Literature Claim**: Forum Issue `#9816d4b` (`[A][15m] Claim: Inkling-2-VESmear — Pass-Cached Value Embeddings + <eos>-Isolated Bigram Smear on Looped Block-AttnRes Trunk`, `/opt/start/arch/README.md` Item `#6`)
- **Rule Compliance**:
  - `test_time_adaptation = false`, zero copy/pointer/copy-mixer modules, zero cross-window state (`stateless_check: true (max_diff: 0.0)`, `causal_check: true (max_diff: 0.0)`, `offsets_check: true`, `roundtrip_check: true`).
  - 100% from-scratch on `/data/train` only (zero `/data/dev` reads anywhere in training or preflight; archive `<= 64 MiB` pure source code).

## Architecture (`Inkling2VESmear`)

1. **Looped Block-AttnRes Trunk (`Inkling 2 Mini`, `D=768, I=2048, L=12` = `3 + 3x6 + 3 = 24` effective layer visits)**:
   - `H=12` query heads, `KV=4` GQA heads (`hd=64`), `5:1` SWA:Full (`sliding_window_size=1024`, full causal attention on layers `5` and `11`), input-conditioned relative-lag bias (`d_rel=16, rel_extent=1024`), Q/K L2 clip (`6.0`) + learnable `q_scale` + `sinks`, `<eos>`-isolated 4-tap static/dynamic causal `sconv`, and Softcapped SwiGLU (`gate_cap=4.0, up_cap=25.0`).
   - Looped 6-layer core (`layers 3..8`, `3` passes) with rank-24 `MessageGate` cross-pass residual queries (`message_queries`) and `BlockAttnRes` depth softmax (`n_layers_per_attn_res_block=2`).
2. **Pass-Cached `LexMix-VE` Value Embeddings (`--use_ve 1`)**:
   - Projects `SurfaceEmbedding`-regularized normed lexical anchor `x0_raw = rms_norm(surface_embed(ids), embed_norm)` via `MuonH`-orthogonalized `ve_proj = nn.Linear(D, KV*hd, bias=False)` (`2.36M` params total across 12 physical layers; **zero** `[V, ...]` memorization tables).
   - On the 6 looped core layers (`3..8`), `ve_core` is computed **once before Pass 0** and reused across all 3 loop passes (`18` core visits for `6` projections = **zero extra GEMM FLOPs on passes 1 & 2**), modulated by pass-indexed per-KV-head gates `ve_gate_w[p], ve_gate_b[p]` (`v_mix = 2*(1 - sig)*v_raw + 2*sig*ve_l`, zero-init `sig=0.5` -> `v_raw + ve_l`) fed into `<eos>`-isolated 4-tap `v_sconv` -> `unweighted_rms_norm_f32`.
3. **`<eos>`-Isolated Bigram Input `Smear` (`--use_smear 1`)**:
   - `hidden_states = x0_raw + (sigmoid(smear_proj(x0_raw[:, :32])) * smear_scale) * shift1_same_doc(x0_raw)`, strictly masked by `same1` across `<eos>` and segment boundaries, zero-initialized (`smear_scale = 0`) for exact step-0 identity while giving Layer-0 `Q_t` and `rel_states` immediate bigram resolution (`</think>\n<tool_call>`, `{"command":`).
4. **Retained Base Stack & 9 Validated Group D Speedups**:
   - Custom `V=32,768` lossless `CopyTikTok` byte-level BPE + fold-away `SurfaceEmbedding` (`model.fold_surface_rows()` folds into `embed.weight` before saving `model.pt`, `embed_wd=0.02`), training-only detached-head `<tool_call>` `ToolCallMTPAdapter` (`k=2, 3`), `DistributedMuonHZeRO1` + tail `SWA` (`swa_reproject=1`), 4-point `[25%, 50%, 75%, 100%]` `unseen_val_bpb` vs `seen_train_bpb` memorization-gap tracker (`mem_curve.json`).
   - Group D modules integrated:
     - `sr-72/d-inkling-attn` (`inkling_attn_fused.py` with `_bwd_dq_kernel` SSA scope fix, offline SM90 verified)
     - `sr-71/d-inkling-attnres` (`inkling_attnres.py` single-pass fused Block-AttnRes Triton fwd+bwd, offline SM90 verified, 0 spills)
     - `sr-56/inkling-tap-major` (`dynamic_sconv_tap_major`)
     - `sr-56/inkling-packed-msggate` (`_msg_gate_fn`)
     - `sr-56/inkling-loop-tuple` + `preserve_rng_state=False`
     - `sr-55/inkling-message-mix` (`in-place out.add_` + compiled `message_attn_res_all`)
     - `sr-56/packed-source-decode` (`PackedDecodeMixin`)
     - `sr-56/span-role-tagger` (`AtomicThinkMixin`)
     - `sr-54/batch-bpe` (`encode_batch(..., num_threads=2)`)
