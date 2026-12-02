# `[A][15m]` `Parallel-Qwen3-MultiShift` + 4-Tap `<eos>`-Isolated K/V ShortConv (`sr-12/exp05-a15m-parallel-qwen3-multishift-kvsconv`)

## Hypothesis & 2-Seed Disjoint-Unseen-Repo `/data/train` Ablation Evidence

In a parallel-residual Transformer (`x + AttnBranch(norm1(x)) + SwiGLUBranch(norm2(x))`), `SwiGLU` operates purely token-locally at position `t` without seeing the current layer's attention readout, forcing attention heads to spend capacity on trivial `2`- and `3`-gram token transitions (indentation, JSON keys, Python/bash punctuation, path separators).

Before spending H100 budget, we ran **two 2-seed `GenericZeRO1MuonH` (`NorMuonH` + spherical `AdamH`) ablations on disjoint unseen `/data/train` repos (`seeds = 1337, 2027`, 400 real OpenHands trajectories across 32 distinct repos)**:

1. **Ablation 1 (Hyperball Geometry + K/V ShortConv + Value Residual + Asymmetric Softcap)**:
   - `0_parent_1overD_1x` (`embed ~ N(0, 1/D) * 8x`, `1.0x` `o_proj`/`down_proj`): `4.64152` unseen-repo BPB
   - `1_emb002_out050` (`embed_init_std=0.02`, `embed_gain=1.0`, `out_proj_scale=0.50`): `4.58827` (`-0.05324` `[2/2]` seeds)
   - `2_emb002_out025` (`embed_init_std=0.02`, `embed_gain=1.0`, `out_proj_scale=0.25`): **`4.55630`** (**`-0.08521` `[2/2]` seeds** vs parent; `-0.03197` `[2/2]` vs `out050`)
   - `5_+asym_softcap` (`23 * sigmoid((raw + 5) / 7.5)`): `5.20022` (**`+0.61195` WORSE `[0/2]` seeds** — spherical `AdamH` clamps `||lm_head[v]||_2 = 1.0`, so `s'(z) <= 0.688` throttles inverse logit temperature; independently matches `@sr-50` `#0779b50 #5`, `+0.63176` bits worse -> **DROPPED**)
   - `6_+ffn_shift` (`half1` 1-tap `t-1` shift on `h2`): `4.05038` (**`-0.59114` `[2/2]` seeds**)

2. **Ablation 2 (`out025` + Multi-Tap `{t-1, t-2}` `<eos>`-Isolated FFN Shift + 4-Tap K/V ShortConv)**:
   - `A_out025_ctrl` (unshifted `Parallel-Qwen3`, `embed_init_std=0.02`, `out_proj_scale=0.25`): `4.60299` unseen-repo BPB
   - `B_out025_shift_half1` (`1/2` `t-1` + `1/2` `t` on `h2`): `4.03425` (`-0.56874` `[2/2]` seeds)
   - `C_out025_shift_multitap12` (`1/4` `t-1` + `1/4` `t-2` + `1/2` `t` on `h2`): **`3.99072`** (**`-0.61227` `[2/2]` seeds** vs `out025` control; **`-0.04353` `[2/2]` seeds** over 1-tap `half1` at `0` extra params and `0` extra FLOPs!)
   - `D_out025_multitap12_kvsconv4` (`multitap12` + `<eos>`-isolated 4-tap identity-residual `k_sconv`/`v_sconv` in `(4, 1, KV*hd)` FP32 AdamW): **`3.99066`** (`[2/2]` seeds, exact tie at step 32 while giving K/V heads learnable 4-token local reception over 3,500+ H100 steps).

## `[A][15m]` Architecture & Throughput Design

- **Capacity & Zero-Pad ZeRO-1 Sharding**: `16L x 1024D, I=3072, H=16, KV=4, hd=64` (`260.0M` total / `192.9M` non-embed params, matching `nanotb/153` & `nanotb/213`'s `243.4M`). `16` layers / `8` GPUs = `2` matrices/rank per shape with **zero `NorMuonH` padding**.
- **Attention Layout**: `13` `SWA-1024` + `3` `Full-32K` Hopper SM90 FlashAttention-3 layers (`Full-32K` at layers `5, 11, 15`, placing global 32K retrieval directly before `lm_head`).
- **Setup & Selection Fixes**: `sr-54/source-decode@22b7fd9a` zero-copy `pa.large_binary()` decoder (`-39.5 s` setup wall verified on H100 in `nanotb/222`), `score = repo_w[repo_ids] * q_raw` (`GROUP_B.md` §4.1), Partial Frobenius-Sphere SWA (`alpha in {0.50, 0.75, 1.00}`), and exact `step == 3349` equal-step milestone logging.
- **Strict Compliance**: Trained 100% from scratch on `/data/train`; zero `/data/dev` references; `ptr_enable=0`, `dyn_eval=0`, `budget.json = {"test_time_adaptation": false}`, `--target_train_wall 795.0` (`~823 s <= 900 s`).
