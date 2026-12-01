# Architecture Specification: Qwen3 (`qwen3`)

## 1. Sources

1. **Official Hugging Face Configurations (Apache-2.0)**
   - `Qwen/Qwen3-0.6B-Base` (`config.json`, commit `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`):
     `https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/config.json`
   - `Qwen/Qwen3-1.7B-Base`, `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-8B-Base`, `Qwen/Qwen3-14B-Base`, `Qwen/Qwen3-32B`:
     `https://huggingface.co/Qwen/Qwen3-8B-Base/raw/main/config.json`
2. **Official Modeling Code (Apache-2.0)**
   - Hugging Face `transformers` tag `v4.51.3`:
     - `https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/configuration_qwen3.py`
     - `https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py`
3. **Technical Report**
   - Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388v1 (May 2025), Section 2 ("Architecture", Table 1 & Table 2) and Section 3.2 ("Pre-training Stage"):
     `https://arxiv.org/abs/2505.09388`
4. **Benchmark Baseline Reference**
   - `baselines/qwen3_130m/` in this repository (port of Marin/Levanter `Qwen3Config` 130M recipe). Per `ARCH_PROTOCOL.md`, the `qwen3` entry in the iso-parameter comparison is the existing Qwen3 130M baseline itself, evaluated under the unified 4,959-step step-schedule protocol.

## 2. Official Qwen3 Architecture Summary

From `modeling_qwen3.py` (`v4.51.3`), `Qwen/Qwen3-0.6B-Base/config.json`, `Qwen/Qwen3-8B-Base/config.json`, and arXiv:2505.09388 Section 2:

- **Backbone**: Dense decoder-only Transformer (`Qwen3ForCausalLM`; Qwen3 also defines MoE models `Qwen3-30B-A3B` and `Qwen3-235B-A22B` with 128 fine-grained routed experts, top-8 routing, no shared experts, and global-batch load-balancing loss, excluded under the protocol's dense-only rule).
- **Attention (`Qwen3Attention`)**:
  - Grouped Query Attention (GQA): Q/KV heads are 16/8 (2:1) in 0.6B and 1.7B, 32/8 (4:1) in 4B and 8B, 40/8 (5:1) in 14B, and 64/8 (8:1) in 32B, with explicit `head_dim = 128` (`attention_bias = false`, `attention_dropout = 0.0`, `use_sliding_window = false`).
  - **QK-Norm**: Per-head `Qwen3RMSNorm(head_dim)` (`q_norm`, `k_norm` of shape `(head_dim,)`) applied to projected queries and keys before rotary embedding.
- **FFN (`Qwen3MLP`)**: Bias-free SwiGLU: `down_proj(silu(gate_proj(x)) * up_proj(x))`, `hidden_act = "silu"`.
- **Normalization (`Qwen3RMSNorm`)**: FP32 variance normalization `x * rsqrt(mean(x^2) + eps)` multiplied by learnable weight (`ones`), `rms_norm_eps = 1e-6`. Official `Qwen3DecoderLayer` uses pre-normalization (`input_layernorm` before attention, `post_attention_layernorm` before MLP) plus final `norm`.
- **Positional Encoding (`Qwen3RotaryEmbedding`)**: Rotate-half RoPE (`rope_scaling = null` at 32K), `rope_theta = 10,000` in base `Qwen3Config` and raised to `1,000,000` via ABF in the 32,768-token long-context stage (`max_position_embeddings = 32768`).
- **Embeddings & Initialization**: `vocab_size = 151936`; `tie_word_embeddings = true` on 0.6B/1.7B/4B and `false` on 8B/14B/32B; Hugging Face default `normal_(mean=0.0, std=0.02)` (`initializer_range = 0.02`).

## 3. Benchmark Configuration (`CONFIG`) and Deviations

Per `ARCH_PROTOCOL.md` ("qwen3: the existing baseline itself"), `model.py` preserves the exact 130M baseline configuration (`baselines/qwen3_130m/model.py`):

| Field | Official Qwen3-0.6B / 8B | `nanosft/arch/qwen3` (`CONFIG`) | Reason |
|---|---|---|---|
| `vocab` | 151,936 | 128,256 | Fixed protocol tokenizer (Marin / Llama-3 vocabulary). |
| `tie_word_embeddings` | True (0.6B) / False (8B) | False (untied `lm_head`) | Fixed protocol embedding + untied head (`d_model = 512`). |
| `seq_len` | 32,768 | 32,768 | Fixed 32K context lock. |
| `hidden` | 1,024 / 4,096 | 512 | Fixed protocol width matching the 130M baseline. |
| `layers` | 28 / 36 | 6 | Baseline depth targeting 22.8M non-embedding parameters. |
| `inter` | 3,072 / 12,288 | 1,792 (`3.5 * hidden`) | Baseline SwiGLU intermediate width targeting 22.8M non-embedding parameters. |
| `heads` / `kv_heads` | 16/8 or 32/8 | 8 / 8 (MHA, 1:1) | Inherited verbatim from the Levanter Qwen3 130M baseline per protocol. |
| `head_dim` | 128 | 64 | Inherited verbatim from the Levanter Qwen3 130M baseline (`hidden / heads = 64`). |
| `q_norm`, `k_norm` | Per-head RMSNorm(`head_dim`) | Per-head RMSNorm(64) | Matches official Qwen3 per-head QK-Norm before RoPE. |
| Sublayer norms | Pre-norm only (2 norms/layer) | `hybrid_norm` (pre + post RMSNorm on attn and MLP; 4 norms/layer) | Inherited from Levanter `Qwen3Config` (`LlamaDecoderLayer` `hybrid_norm=True`) in `baselines/qwen3_130m`. |
| `eps` | `1e-6` | `1e-5` | Inherited from Levanter `LlamaConfig` norm epsilon in `baselines/qwen3_130m`; weight applied in FP32 to prevent compiled bf16 gradient NaNs. |
| `rope_theta` | `1,000,000.0` (32K stage) | `500,000.0` | Inherited from `baselines/qwen3_130m` (`ROPE_THETA=500000`). |
| Document masking | Standard causal / packed | Causal within document (reset after `EOS_ID = 128001`); RoPE positions `0..T-1` per window | Fixed baseline data/attention semantics (`GrugLmExample.causal`). |
| Weight init | `N(0, 0.02)` | `trunc_normal(-3, 3)` scaled by `1/sqrt(fan_in)` (Linear), `1/hidden` (`embed`), `1/sqrt(hidden)` (`lm_head`, shared draw with `embed`) | Inherited from Levanter/Haliax initialization in `baselines/qwen3_130m` (paired with norm-preserving MuonH/AdamH). |

## 4. Parameter Counts and FLOPs/Token (at T = 32,768)

| Quantity | Formula | Exact Count | Millions |
|---|---|---|---|
| Token embedding (`embed.weight`) | `128,256 * 512` | 65,667,072 | 65.67M |
| Untied output head (`lm_head.weight`) | `128,256 * 512` | 65,667,072 | 65.67M |
| Embedding + `lm_head` | `2 * 128,256 * 512` | 131,334,144 | 131.33M |
| Per-layer projections (`q,k,v,o` + `gate,up,down`) | `4 * 512^2 + 3 * 512 * 1792` | 3,801,088 | 3.80M |
| Per-layer RMSNorm weights | `4 * 512 + 2 * 64` | 2,176 | 0.002M |
| Non-embedding parameters (6 blocks + final `norm`) | `6 * 3,803,264 + 512` | **22,820,096** | **22.82M** |
| Active non-embedding parameters (dense) | `22,820,096` | **22,820,096** | **22.82M** |
| **Total parameters** | `131,334,144 + 22,820,096` | **154,154,240** | **154.15M** |

Target check: `22,820,096` non-embedding parameters is within `22.8M +- 5%` (`[21,660,000, 23,940,000]`, `+0.09%`).

### FLOPs per Token at `T = 32,768` (single full-window causal upper bound)

- **Block linear matmuls (forward, 6 layers)**:
  `6 * (2 * 4 * 512^2 + 2 * 3 * 512 * 1792) = 45,613,056` (`45.61M` FLOPs/token)
- **Causal self-attention `QK^T` + `AV` (forward, 6 layers, `T = 32,768`)**:
  `6 * (4 * (32,768 / 2) * 512) = 201,326,592` (`201.33M` FLOPs/token)
- **Output head `lm_head` (forward)**:
  `2 * 512 * 128,256 = 131,334,144` (`131.33M` FLOPs/token)
- **Total Forward FLOPs/token (causal)**: `378,273,792` (`378.27M` FLOPs/token)
- **Total Forward + Backward (3x) FLOPs/token (causal)**: **`1,134,821,376` (`1.135 GFLOPs/token`)**
- *(Levanter full `T x T` attention convention: `584,318,976` forward = `584.32M` FLOPs/token; `1,752,956,928` forward+backward = `1.753 GFLOPs/token`.)*

### Runtime Requirement

GPU training and GPU scoring require the cached FlashAttention-3 varlen kernel `kernels-community/flash-attn3` (`version=1`) via `kernels.get_kernel`. CPU execution automatically falls back to exact per-document causal `torch.nn.functional.scaled_dot_product_attention`.
