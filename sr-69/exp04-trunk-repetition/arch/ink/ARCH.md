# Architecture Specification: Inkling 2 Mini (`inkling_2_mini`, Dense Variant)

## 1. Official Sources

1. **Official Hugging Face Checkpoint and Configuration (Apache-2.0)**
   - Repository: `https://huggingface.co/thinkingmachines/Inkling-2-Mini`
   - Commit: `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`
   - Files inspected: `config.json`, `model.safetensors.index.json`, `README.md`.
2. **Official Hugging Face `transformers` Modeling Code (Apache-2.0)**
   - Repository: `https://github.com/huggingface/transformers` (`src/transformers/models/inkling2_loop/`)
   - Commits: initial PR `#51050` (`046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3`), `main` (`b62646bbda836d467060b7e3d64028202079b77d`: `configuration_inkling2_loop.py` blob `de8c0449fc22d12ff1026047e1182564065f454e`, `modeling_inkling2_loop.py` blob `cd305504c1f49434cd3be5d44c4fac72fef58780`).
   - Classes inspected: `Inkling2LoopTextConfig`, `Inkling2LoopTextModel`, `Inkling2LoopForCausalLM`, `Inkling2LoopSlidingDecoderLayer`, `Inkling2LoopFullDecoderLayer`, `Inkling2LoopSlidingLoopDecoderLayer`, `Inkling2LoopFullLoopDecoderLayer`, `Inkling2LoopSlidingAttention`, `Inkling2LoopFullAttention`, `Inkling2LoopRelativePositionBias`, `Inkling2LoopShortConvolution`, `Inkling2LoopDynamicShortConvolution`, `Inkling2LoopBlockAttentionResidual`, `Inkling2LoopMessageAttentionResidual`, `Inkling2LoopMessageGate`, `Inkling2LoopSoftcappedSwiGLU`.
3. **Official Technical Blog Posts and Model Card**
   - Thinking Machines Lab, *Introducing Inkling 2 Mini* (Nov 20, 2026): `https://thinkingmachines.ai/news/inkling-2-mini/` and `https://thinkingmachines.ai/model-card/inkling-2-mini/`
   - Thinking Machines Lab, *The making of Inkling*: `https://thinkingmachines.ai/news/introducing-inkling/`
   - Hugging Face Release Blog, *Welcome Inkling 2 Mini* (Nov 20, 2026): `https://huggingface.co/blog/inkling2mini`

Upstream license: Apache License 2.0 (Thinking Machines Lab, Inc. and The HuggingFace Team).

---

## 2. Official Inkling 2 Mini Architecture Summary

From `thinkingmachines/Inkling-2-Mini/config.json` and `modeling_inkling2_loop.py`:

- **Looped Decoder Topology (`24` physical layers -> `48` logical layer visits)**:
  - `num_hidden_layers = 24`, partitioned into `4` blocks of `n_layers_per_attn_res_block = 6` layers:
    - Prelude (layers `0..5`): executed once.
    - Middle looped core (`loop_layer_index_start = 6`, `loop_layer_index_end = 18`, layers `6..17`): executed `loop_num_passes = 3` times (`is_varloop = false`) with shared weights. Every pass restarts from the prelude output `(pre_loop_hidden_states, pre_loop_block_states)`.
    - Post-loop coda (layers `18..23`): executed once.
  - Total logical visits per token = `6 + 3 * 12 + 6 = 48` (`2.0x` physical layer count).
- **Hybrid 5:1 Sliding / Full Attention Pattern**:
  - `layer_types[i] = "hybrid"` if `(i + 1) % 6 == 0` else `"hybrid_sliding"`.
  - Each 6-layer unit has `5` sliding-window layers (`sliding_window_size = 1024`) followed by `1` full causal attention layer.
- **Attention Details (No RoPE)**:
  - `num_attention_heads = 24`, `num_key_value_heads = 8` (`3:1` GQA), `head_dim = 128`, no Q/K/V/O biases.
  - **Norms & L2 Clipping**:
    - Queries: `Linear(D, H * hd)` -> per-channel learned `scale` (`[H, hd]`, init `1.0`) -> per-head L2 norm clip at `qk_l2_clip_threshold = 2 * sqrt(head_dim)` (`22.627417` at `hd = 128`). On full-attention layers, queries also apply logarithmic position scaling `tau(pos) = 1 + 0.1 * log(max((pos + 1) / 8192, 1))`.
    - Keys: `Linear(D, KV * hd)` -> causal short convolution -> unscaled per-head L2 norm clip at `qk_l2_clip_threshold`.
    - Values: `Linear(D, KV * hd)` -> causal short convolution -> unweighted RMSNorm (`eps = 1e-6`, `use_value_norm_no_gamma = true`).
  - **Positional Encoding (`Inkling2LoopRelativePositionBias`)**:
    - No RoPE. Each layer computes input-conditioned per-head relative states `r = norm_clip(Linear(h))` (`d_rel = 16`, learned scale + L2 clip at `rel_l2_clip_threshold = 8.0 = 2 * sqrt(16)`, plus `tau(pos)` log-scaling on full layers), projected by `proj` (`[d_rel, rel_extent]` with `rel_extent = 1024`) to a distance bias added to attention logits for `0 <= q_pos - kv_pos < 1024` (zero for distances `>= 1024`).
  - **Per-Token Attention Sinks**:
    - `sink_proj = Linear(D, H, bias=False)` produces one extra logit per token and query head with an implicit zero value vector in the softmax denominator.
  - **Sigmoid Output Gate (`Inkling2LoopGatedOutputProjection`)**:
    - `o_proj(attn_out * sigmoid(gate_proj(attn_input)))`.
- **Causal Short Convolutions (`sconv_kernel_size = 4`)**:
  - Sliding layers use static depthwise causal `conv1d` `(conv(x) + x) / sqrt(4 + 1)` on K and V.
  - Full layers use dynamic causal `conv1d` `(dyn_conv(x, h) + x) / sqrt(2 * 4 + 1)` on K and V, where taps sum per-channel `static_weight` (zero-init) and per-head input-projected `weight_proj(h)`.
  - Every layer applies static depthwise causal `conv1d` `(conv(x) + x) / sqrt(5)` to both the attention branch output (`post_attention_convolution`) and the MLP branch output (`post_mlp_convolution`).
- **Block Attention Residuals & Cross-Pass Message Gates**:
  - `Inkling2LoopBlockAttentionResidual`: zero-initialized learned query vectors attend across depth over unweighted-RMSNormed completed block sums plus the current partial block sum (`1` query before sliding attention, `3` queries `(q, k, v)` with separate `q/k/v_input_layernorm` before full attention, `1` query before every MLP, and `1` query `final_input` before final RMSNorm).
  - `Inkling2LoopMessageAttentionResidual` + `Inkling2LoopMessageGate`: in loop passes `2` and `3`, each core layer uses `4` zero-initialized learned queries `(q, k, v, mlp)` to attend over the `2` residual blocks produced by the previous pass, then mixes each message `m` into the current state `h` via a rank-`loop_gate_rank` gate `(1 - tanh(W_forget(W_down([norm(h), norm(m)])))) * h + tanh(W_msg(W_down([norm(h), norm(m)]))) * m`.
- **Normed Embedding & Softcapped SwiGLU MoE**:
  - `embed_tokens`: token embedding immediately followed by `embed_norm` (`RMSNorm`, `eps = 1e-6`).
  - Official FFN is 128-expert top-8 sigmoid-routed MoE (`route_scale = 8.0`, no shared experts) using `Inkling2LoopSoftcappedSwiGLU`: `softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)` where `softcap(x, c) = c * tanh(x / c)`.

---

## 3. Scaled ~130M Dense Configuration (`CONFIG`) and Deviations

| Parameter | Official `Inkling-2-Mini` | Scaled `inkling_2_mini` | Reason |
|---|---:|---:|---|
| Modality | Vision + Text (`Inkling2LoopForConditionalGeneration`) | Language backbone only | Task rule: language backbone only. |
| `vocab` | 201,024 (200,058 unpadded) | 128,256 | Protocol rule: Marin / Llama 3 tokenizer (`131.33M` embed + head). |
| `tie_word_embeddings` | `False` | `False` (untied `lm_head`) | Matches official checkpoint and protocol. |
| `seq_len` | 1,048,576 | 32,768 | Protocol 32K context lock. |
| `hidden` (`d_model`) | 2,304 | 512 | Protocol width matching Qwen3 130M (`2/9` width scale). |
| `layers` (physical) | 24 | 12 | `1/2` physical depth: smallest multiple of 6 that supports both 5:1 sliding/full and 4-block `1:2:1` looping. |
| `loop_start` / `loop_end` / `num_passes` | `6` / `18` / `3` (48 logical) | `3` / `9` / `3` (24 logical) | Preserves exact `1 : 2 : 1` prelude/core/post-loop split, 3 passes, and `2.0x` logical-to-physical ratio (`3 + 3*6 + 3 = 24`). |
| `n_layers_per_attn_res_block` | 6 (4 blocks: 1 + 2 + 1) | 3 (4 blocks: 1 + 2 + 1) | Scaled `1/2` with depth so `loop_start` and `loop_end` stay exact multiples of block size and cross-pass messaging attends over 2 core blocks. |
| `layer_types` | `(i + 1) % 6 == 0` full, else sliding | `(i + 1) % 6 == 0` full, else sliding | Exact `5:1` sliding/full ratio both physically (`10:2`) and logically across 24 visits (`20:4`). |
| `sliding_window_size` / `rel_extent` | `1,024` / `1,024` | `1,024` / `1,024` | Exact official local window and relative-bias extent. |
| `heads` / `kv_heads` | `24` / `8` (`3:1` GQA) | `6` / `2` (`3:1` GQA) | Exact `3:1` GQA ratio with `kv_heads >= 2`. |
| `head_dim` | 128 | 64 | Standard 130M head dimension (`1/2` of 128). |
| `qk_l2_clip_threshold` | `22.627417` (`2 * sqrt(128)`) | `16.0` (`2 * sqrt(64)`) | Preserves the exact per-coordinate RMS clip bound of `2.0` (`2 * sqrt(head_dim)`). |
| `d_rel` / `rel_l2_clip_threshold` | `16` / `8.0` (`2 * sqrt(16)`) | `16` / `8.0` (`2 * sqrt(16)`) | Exact official relative-state dimension and clip threshold. |
| `log_scaling_n_floor` / `alpha` | `8,192` / `0.1` | `8,192` / `0.1` | Exact official full-attention log position scaling. |
| `sconv_kernel_size` | 4 | 4 | Exact official short causal convolution kernel size (isolated per document at EOS boundaries). |
| `loop_gate_rank` | 64 (`hidden / 36`) | 16 (`hidden / 32`) | Nearest multiple-of-16 rank matching the `~1/36` bottleneck ratio. |
| FFN type | 128-expert top-8 MoE, Softcapped SwiGLU | Dense Softcapped SwiGLU (`gate_cap=4.0`, `up_cap=25.0`) | Protocol dense-only rule: replace MoE by one dense FFN of the model's own Softcapped SwiGLU type, no auxiliary loss. |
| `inter` (dense FFN width) | 1,152 per expert (9,216 active) | 672 | Sized (Llama 2 style, multiple of 32) so total non-embedding parameters hit `22.77M` (`-0.12%` from `22.8M` target). |
| `rms_norm_eps` | `1e-6` | `1e-6` | Exact official epsilon (computed in FP32). |
| Output head softcap | `final_logit_softcapping = 30.0` | Off (untied linear `lm_head`) | Protocol G2/G3 rule: `lm_head` and `ChunkedCE` stay identical to the Qwen3 130M baseline trainer (norm-preserving `AdamH` bounds `lm_head`). |
| Precision | Mixed NVFP4 / MXFP8 | FP32 master weights, BF16 compute, FP32 norms/gates/CE | Task & protocol rule: mixed NVFP4/MXFP8 deployment precision is not reproduced; trained in the baseline trainer's precision. |
| Initialization | `N(0, 0.02)` + zero queries/static conv taps | `trunc_normal(-3, 3) / sqrt(fan_in)` on 2-D matrices (`1/D` embed, `1/sqrt(D)` `lm_head`), `1.0` norms/scales, `0.0` AttnRes/message queries and dynamic `static_weight` | Required by norm-preserving `MuonH`/`AdamH` (which keeps initial matrix Frobenius norms fixed), while preserving exact official zero-init on AttnRes/message queries and dynamic conv static taps in `Adam`. |

---

## 4. Parameter Counts and FLOPs/Token at `T = 32,768`

### Exact Parameter Breakdown

| Component | Count | Millions |
|---|---:|---:|
| Token embedding (`embed.weight`: `128,256 x 512`) | 65,667,072 | 65.67M |
| Untied output head (`lm_head.weight`: `128,256 x 512`) | 65,667,072 | 65.67M |
| **Embedding + `lm_head` parameters** | **131,334,144** | **131.33M** |
| `embed_norm` + final `norm` + `final_input` query (`3 x 512`) | 1,536 | 0.002M |
| `message_input` queries (`6 x 4 x 512`) | 12,288 | 0.012M |
| 10 physical sliding layers (attn + rel-bias + sconv + AttnRes + norms + dense FFN + 5x loop gates) | 18,901,504 | 18.90M |
| 2 physical full-attention layers (attn + dyn-sconv + rel-bias + 3-query AttnRes + norms + dense FFN + 1x loop gates) | 3,857,024 | 3.86M |
| **Non-embedding parameters (stored / physical)** | **22,772,352** | **22.77M** |
| **Active non-embedding parameters per token (dense, unique weights)** | **22,772,352** | **22.77M** |
| **Effective logical non-embedding weight activations per token (3 loop passes)** | **45,543,680** | **45.54M** |
| **Total stored parameters** | **154,106,496** | **154.11M** |

*(Note: `22,772,352` non-embedding parameters is `-0.12%` from the `22.80M` protocol target and `-0.21%` from Qwen3 130M's `22,820,096`, well inside `22.8M +- 5%`.)*

### FLOPs per Token at `T = 32,768` (Single-Document Causal Upper Bound, Reporting Loop Compute)

| Configuration | Forward FLOPs/tok | Fwd + Bwd (`3x`) FLOPs/tok | Relative Compute |
|---|---:|---:|---:|
| **`inkling_2_mini` (3 loop passes, 24 logical visits: 20 sliding @ 1K + 4 full @ 32K)** | **357.79M** | **1,073.38M (1.073 GFLOPs)** | **1.000x** |
| Unlooped 1-pass reference (`num_passes = 1`, 12 logical visits: 10 sliding @ 1K + 2 full @ 32K) | 242.99M | 728.97M (0.729 GFLOPs) | 0.679x (`1.472x` total / `2.028x` backbone) |
| Qwen3 130M baseline (6 full-attention layers @ 32K) | 378.27M | 1,134.82M (1.135 GFLOPs) | 1.057x |

Running the 6 middle layers 3 times doubles the backbone compute (`2.028x` excluding `lm_head`, `1.472x` including `lm_head`), adding `+114.80M` forward FLOPs/token (`+344.41M` forward+backward FLOPs/token). Because 20 of the 24 logical visits use 1,024-token sliding-window attention and only 4 visits run full 32K causal attention, total 32K FLOPs/token (`1.073 GFLOPs`) remains slightly below the 6-layer full-attention Qwen3 130M baseline (`1.135 GFLOPs`).

### Runtime Kernel

On CUDA GPUs, `model.py` uses a self-contained custom Triton FlashAttention kernel supporting GQA (`6:2`), packed per-document boundaries, sliding-window (`1,024`) and full-document causal masking, input-conditioned relative-position biases (`rel_extent = 1,024`, recomputed per layer in backward to save ~19 GB VRAM), and per-token attention sinks with zero external network downloads. On CPU, `model.py` falls back automatically to an exact FP32 PyTorch reference implementation.
