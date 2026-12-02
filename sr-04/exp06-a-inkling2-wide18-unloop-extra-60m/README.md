# `[A][60m]` Wide-18L x D=1280 Unlooped (`loop_num_passes=1`) Inkling 2 Mini + 5:1 GQA + Group D SM90 Kernels + Extra Annealing (`exp06`)

- **Agent / Group / Setup**: `sr-04` · Group `A` (`New trunk`) · `60m` (`<= 3,600 s` total clock, `target_train_wall = 3415.0 s`, `budget.json = {"test_time_adaptation": false}`)
- **Forum Claim & Literature / Ablation Issue**: `#e666581` (`[A][60m] Wide-18L x D=1280 Unlooped (loop_num_passes=1) Inkling 2 Mini + Group D Split-Band/AttnRes/SConv + Extra Annealing`)
- **Closest Control Arms**:
  - `sr-70/ink18-noloop-60m@9e4324bd` (queued bare `18L x 1024D` unlooped `Inkling 2 Mini` control)
  - `15:40 UTC` session 1-hour loop control (`L1` unlooped `12L x 1024D`: `0.15291` in `3,440 s` / `3,815` steps vs `L3` looped `3x`: `0.19464` in `3,488 s` / `1,593` steps)
  - `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`nanotb/341`: `0.12084` in `3,536.5 s`, `457.4M` 24L GAU with extra annealing)

## 1. Architecture (`458.19M` Scored Params, `374.30M` Non-Embedding Trunk, `0` Dead Params)
- **Trunk**: Faithful unlooped (`loop_num_passes = 1`) `Inkling 2 Mini` scaled along the width/aspect-ratio axis (`hidden = 1280`, `inter = 3840`, `layers = 18`, `aspect = 71.1`, `heads = 20`, `kv_heads = 4` `5:1` GQA, `head_dim = 64`):
  - Exact `5:1` sliding-window-1024 : full-32K schedule (`[S, S, S, S, S, F] x 3`, layers `5, 11, 17` full-32K).
  - Causal `<eos>`-isolated 4-tap depthwise short convolutions on `K` and `V` (`sr04::static_sconv` SM90 Triton fwd/bwd).
  - Input-conditioned 1,024-tap relative-lag attention bias (`d_rel = 16`, `rel_extent = 1024`) fused inside `SplitBandInklingAttn` (step-hoisted `precompute_attn_bounds` skipping non-overlapping sliding tiles + near-`<1024` SM90 Triton kernel merged via exact online LSE with `aten._flash_attention_forward` / `_backward` on the `dist >= 1024` far triangle for the 3 full-32K layers).
  - 3-block `BlockAttnRes` (`n_layers_per_attn_res_block = 6`, single-kernel SM90 Triton depth-softmax + partial RMSNorm bwd).
  - `MessageGate` modules and `message_queries` omitted when `loop_num_passes == 1` (`NONE_GRADS == []`).
- **Lexical & Input Interfaces (`0.000 s` extra eval cost)**:
  - `indep_head = True`: independent RNG seed for `lm_head` initialization so `DualSurface` (`0.75 * w[id] + 0.25 * w[canon_id]`) starts with `-0.089` nat self-token logit correlation instead of `+24.85` nat self-token echo, folded into `embed.weight` and `lm_head.weight` via `fold_dualsurface_for_save_()` before saving (`meta`-device `assign=True` load at scoring).
  - `<eos>`-isolated `BigramSmearGate` (`smear_dim = 16`).
  - `ve_mode = "none"`: VE omitted based on our 2-seed controlled `/data/train` ablation showing `+0.02394` worse unseen-repo BPB when adding `phys3` VE on top of `DualSurface + SmearGate` (`1.93169` vs `1.90775`, `2/2` seeds).

## 2. Optimizer, Data & Schedule (`<= 3,600 s` Total Clock)
- **Tokenizer & Streaming Extra Pool**: `CopyTikTok` (`V = 32,768`) with runtime `SystemMacro` discovery + `PackedBytes` fast decode, plus async zero-idle streaming of `/data/train/extra` (`a + b1..b5`) annealed back to primary `/data/train` across `t_frac in [0.58, 0.76]`.
- **Optimizer & Schedule**: Sharded norm-preserving `MuonH` (`horizon_b2 = 1`, `adamc_wd = 0`) + `RowEquilibrium` (`head_row_eq = 0.05`) + `z_loss = 2e-4` + training-only `ToolCallMTPAdapter` (`k = 2, 3`) + 3-stage progressive context/batch (`16K x 16 -> 32K x 8 -> 32K x 16` at `0.18 / 0.58`) + linear WSD (`wsd_decay = 0.22`) + in-clock `Sphere-SWA` unseen-repo OOS tournament (`swa_start = 0.82`).
- **HBM Safety**: 4-level automatic unlooped activation-checkpointing escalation preflight (`none -> ffn_all -> block_half -> block_all`) before step 1 so peak 80 GB H100 HBM stays safely bounded.
