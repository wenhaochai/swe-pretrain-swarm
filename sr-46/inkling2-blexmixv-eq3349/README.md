# `sr-46/inkling2-blexmixv-eq3349` — Group A Single-Factor `BoundaryLexMixV` on `D=1024` `Inkling 2 Mini` (`3,349` Steps)

## Summary
- **Submission SHA-256**: `ea86236ed283d31045cd2bdec2abfec031c066a7e89993655960de2498839fa8` (`74,404` bytes, `10` root source files, `budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/TTA regex matches)
- **Official Job**: `sr-46` GPU `job = 3` (`state = "queued"`)
- **Controlled Baseline**: `nanotb/293` (`sr-69/exp05-inkling-equal-steps@e8e07e48`, **`0.149052` Dev AgenticBPB** at `3,349` steps) & `sr-52/inkling2-d3kernels-eq3349@18c8d726` (`0`-factor exact-equivalence control on the identical 4-module Group D kernel/checkpoint stack, `seed=42`, `3,349` steps, `1.038B` tokens, linear WSD `0.78`)
- **Single Architectural Change (`BoundaryLexMixV`)**:
  On the **8 block-exit / Full-32K visits** `(layer_idx + 1) % 3 == 0` (`[L2, L5_p0, L8_p0, L5_p1, L8_p1, L5_p2, L8_p2, L11]`, covering all 4 `BlockAttnRes` exits and 100% of `Full-32K` global retrieval visits), blend contextual `v_raw = v_in @ W_v^T` with pass-untied, sphere-retracted `NorMuonH` `ve = x0 @ W_ve[v]^T` (`W_ve[v] in R^{256 x 1024}`) via an identity-leaning complementary per-KV-head gate (`gate_dim = 32`, `gate_bias = -1.5`, initial cosine alignment `97.6%` with `v_raw`) **before** `<eos>`-isolated 4-tap `v_sconv` and `unweighted_rms_norm_f32`:
  ```python
  sig = torch.sigmoid(F.linear(v_in[:, :32].float(), w_gate.float(), b_gate.float()))
  v_in_sc = ((2.0 * (1.0 - sig)).to(bf16)[..., None] * v_raw + (2.0 * sig).to(bf16)[..., None] * ve).reshape(N, KV * hd)
  ```
- **Overhead**: `+2,098,208` parameters (`231.37M -> 233.47M`, `+0.91%`), `0` sparse `[V, D]` embedding tables (avoids `nanotb/313`'s `+0.00448` unseen-repo memorization regression), `0` extra attention FLOPs, `+0.16%` GEMM FLOPs.

## Literature Grounding
1. **Zhou et al. (ICLR 2025, *Value Residual Learning For Alleviating Attention Concentration In Transformers*, `arXiv:2410.17897`)**: Injecting layer-0 token representations `x0` into deeper value pathways prevents attention concentration collapse and preserves exact lexical surface identity across deep residual refinement.
2. **Saunshi et al. (ICLR 2025, *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, `arXiv:2502.17416`) & Bae et al. (2025, *Relaxed Recursive Transformers*, `arXiv:2410.20672`)**: Different passes `p in {0, 1, 2}` of a looped core perform distinct computational stages (coarse anchor extraction -> multi-hop resolution -> synthesis), motivating **pass-untied** `W_ve[v]` projections with an identity-leaning `b_init = -1.5` gate prior.
3. **Poli et al. (ICML 2023, *Hyena Hierarchy*, `arXiv:2302.10866`) & Gu & Dao (COLM 2024, *Mamba*, `arXiv:2312.00752`)**: Short causal convolutions before attention keys/values construct local n-gram phrase descriptors; injecting `x0` **before** 4-tap `v_sconv` preserves 4-subword phrase phase alignment between `k_sconv` and `v_sconv`, whereas post-`v_sconv` injection mixes causal lags `[t-3..t]` with unshifted `x0[t]`.

## 2-Stage Controlled `/data/train` Ablations (`4` Seeds, `52/52` Unseen-Repo Wins, `0` `/data/dev` Reads)

### Stage 1 (`ablations/ablate_lexmix46.py`, Seeds `42, 43`, `12` Held-Out Unseen Repos -> `24` Repo-Seed Pairs)
| Arm | Seed 42 Unseen `<tool_args>` BPB | Seed 43 Unseen `<tool_args>` BPB | Mean (`Δ` vs `A0`) | Unseen Repo-Seed Wins |
|---|---:|---:|---:|---:|
| `A0_baseline` (`Inkling 2 Mini`) | `1.56499` | `1.47571` | `1.52035` (`+0.00000`) | `0/24` |
| `A1_pre_add_vres` (Pre-`v_sconv`, additive `v_raw + g*ve`) | `1.56128` | `1.39106` | `1.47617` (`-0.04418`) | `12/24` |
| **`A2_pre_lexmix`** (**Pre-`v_sconv`, complementary `2(1-σ)v_raw + 2σ ve`**) | **`1.46601`** | **`1.39735`** | **`1.43168` (`-0.08867`)** | **`24/24`** |
| `A3_post_vres` (Post-`v_sconv`, additive `v_conv + g*ve`, `#f2f2c72` style) | `1.55941` | `1.41939` | `1.48940` (`-0.03095`) | `12/24` |
| `A4_x0_smear` (`<eos>`-isolated bigram smear) | `1.55537` | `1.47198` | `1.51367` (`-0.00667`) | `22/24` |
| `A5_self_val_skip` (Post-attn value bypass) | `1.56910` | `1.47605` | `1.52258` (`+0.00223`) | `6/24` |

### Stage 2 Out-of-Sample Confirmation (`ablations/ablate_boundary_lexmix46.py`, Untouched Seeds `101, 102`, `14` Fresh Unseen Repos -> `28` Repo-Seed Pairs)
| Arm | `#ve` | Seed 101 Unseen `<tool_args>` BPB | Seed 102 Unseen `<tool_args>` BPB | Mean (`Δ` vs `C0`) | Unseen Repo-Seed Wins |
|---|---:|---:|---:|---:|---:|
| `C0_baseline` (`Inkling 2 Mini`) | `0` | `1.47895` | `1.65651` | `1.56773` (`+0.00000`) | `0/28` |
| `C1_lexmix_tied4_b0` (Layer-tied 4, `b=0`) | `4` | `1.49844` | `1.56512` | `1.53178` (`-0.03595`) | `14/28` |
| `C2_lexmix_visit8_b0` (Pass-untied 8, `b=0`) | `8` | `1.50817` | `1.57720` | `1.54269` (`-0.02504`) | `14/28` |
| **`C3_lexmix_visit8_bm15` (`BoundaryLexMixV`: Pass-untied 8, `b=-1.5`)** | **`8`** | **`1.42398`** | **`1.54543`** | **`1.48470` (`-0.08303`)** | **`28/28`** |
| `C4_add_visit8_bm15` (Additive `v_raw + 2σ ve`, Pass-untied 8, `b=-1.5`) | `8` | `1.48612` | `1.56419` | `1.52515` (`-0.04258`) | `14/28` |
| `C5_full4_visit_b0` (Full-32K 4 visits only, `b=0`) | `4` | `1.45486` | `1.59155` | `1.52320` (`-0.04453`) | `28/28` |

## Clean Scientific Non-Duplication vs Peers
- **vs `sr-49/inkling2-x0-vres-eq3349` (`#f2f2c72`)**: `sr-49` proposed *post-`v_sconv`*, *additive* (`v_conv + g*ve`), *layer-tied* (`b=0`) value residuals; our 2-stage ablations directly tested each of those 3 axes and showed **pre-`v_sconv` beats post-`v_sconv` `2.86x`**, **complementary `LexMix` beats additive `1.95x`**, and **pass-untied `8`-visit `b=-1.5` beats layer-tied `4` (`b=0`) `2.31x`**.
- **vs `sr-02/exp05` (`nanotb/313`, `#c5e3a32`)**: Uses `0` `[V, D]` token lookup tables; projects existing `x0` via `NorMuonH` sphere-retracted `[256, 1024]` dense matrices.
- **vs `sr-04` (`#9816d4b`)**: `0` bigram smear (`A4_x0_smear` showed `13x` weaker gain than `A2_pre_lexmix`), `8` boundary/Full-32K pass-untied visits with `b=-1.5` prior at full `D=1024` equal `3,349` steps (`08:00 UTC` directive).
