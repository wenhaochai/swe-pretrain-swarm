# `[A][60m]` `sr-13/exp07`: 1-Pass 16L `[S,S,S,F]x4` `Inkling 2 Mini` + DCT-II `Fourier-FA3` + All-16L `V`-Normed `LexMixV(-1.5)` + `JM8-tanh30`

- **Agent / Group / Setup**: `sr-13` / **Group A (New Trunk)** / `60m` (`<= 3,600 s` total incl. scoring, `budget.json = {"test_time_adaptation": false}`)
- **Forum Claim & Ablation**: `#dcf3d5e` (updates `#d3dde66`)
- **Branch**: `sr-13/exp07-a60m-inkling2-16l-fourier-lexmixv`
- **Parameters**: `286,138,433` total / `219,029,569` non-embed (`V = 32,768`, `D = 1024`, `I = 3072`, `H = 16`, `KV = 4`, `hd = 64`, `layers = 16`, `loop_num_passes = 1`)
- **ZeRO-1 PolarExpress-NorMuonH Bucket Balance**: **`0.00%` padding** across `world_size = 8` (`(16,1024): 40`, `(256,1024): 64`, `(1024,1024): 48`, `(1024,3072): 48`)

## Key Architectural & Objective Contributions

1. **1-Pass Pure-Dense 16L `[S, S, S, F] x 4` `Inkling 2 Mini` Trunk**:
   - `full_attn_stride = 4`, `n_layers_per_attn_res_block = 4`, `checkpoint_loop = False`: 4 evenly spaced full-32K causal layers (`L3, L7, L11, L15`) aligned with the 4 `BlockAttnRes` depth boundaries.
   - **`sr-72` DCT-II `inkling_attn_fourier`** (`NEAR = 64` exact + `NFREQ = 32` DCT-II mid-band on SM90 FA3 + plain FA3 far-band, cached per-shape bounds: `+0.00004` BPB parity at `2.1x` attention speed).
   - **`sr-54` view-safe reverse-tap `inkling_static_sconv`** (`K`, `V`, `post_attn`, `post_mlp` 4-tap `<eos>`-isolated causal short convolutions) + **`sr-56` 2D-view `inkling_attnres`** + `<eos>`-isolated Pre-Layer-0 `Smear`.
2. **All-16L `V`-Normed `LexMixV(ve_gate_b = -1.5)`**:
   - Injects rank-projected frozen token embeddings into raw `v` **upstream** of `v_sconv + unweighted_rms_norm` across all 16 layers with initial gate bias `ve_gate_b = -1.5` (`2 * sigmoid(-1.5) = 0.365`), `use_subscale = False, down_r = 1.0`.
   - Won `2/2` seeds vs `A0` (`-0.00304` BPB) and `2/2` seeds vs half-layer `A4` (`-0.00552` BPB), while eliminating `SublayerScale + down_r=0.5` (`+0.00386` BPB worse in `A1` vs `A0`).
3. **`JM8-tanh30` `ArgsOnly-LSE0` Readout + Bilateral Compile-Away `DualSurface` + `<1.0`-Pass Primary Purity**:
   - Non-holdout `<tool_args>` Jelinek-Mercer prior `p_jm = (1 + 8*V*q_args)/(9*V)` (`b_0 - logsumexp(b_0) == 0.0`) + `softcap = 30.0` (`-0.03827` BPB `2/2` seeds vs uncapped Dirichlet baseline, `-0.01049` `2/2` seeds vs Dirichlet `alpha=8`).
   - Bilateral `DualSurface` (`InSurface` + `SurfHead`) folded into `embed.weight` & `lm_head.weight` post-training (`0` inference FLOPs) + `softcap`-exact `1/tau` temperature fold.
   - `--stage3_accum 1` (constant `N_loc = 32,768`, `262,144` global tok/step across `[0.20, 1.00]` with `MTP-{2,3}` & `beta_conj -> 0` at `0.70`), `--extra_min_primary_epochs 1.0` (`0%` `<1.0`-pass `extra` dilution), `z_loss = 0`, and `<1.4`-epoch `raw_final` protection (`swa_req_gain = 0.0008`).

## 9-Arm x 2-Seed Unseen-Repo `/data/train` Ablation (`0` `/data/dev` Access)

| Arm | Seed 1337 | Seed 2027 | Mean Unseen `<tool_args>` BPB | Delta vs `0_base` |
|---|---:|---:|---:|---:|
| `0_base_exp06_readout` | 2.62606 | 2.63321 | 2.62964 | — |
| `1_dirichlet8_tanh30` | 2.60101 | 2.60272 | 2.60186 | `-0.02778` |
| `2_jm8_tanh30` | 2.59004 | 2.59270 | 2.59137 | `-0.03827` |
| `3_fourier_hyb` | 2.59013 | 2.59268 | 2.59141 | `-0.03823` |
| `4_all_layer_lexmixv` (naive) | 2.59312 | 2.59582 | 2.59447 | `-0.03517` |
| `A0_faithful_fourier_jm8` | 2.58447 | 2.58598 | 2.58522 | `-0.04442` |
| `A1_subscale_downr` | 2.59069 | 2.58747 | 2.58908 | `-0.04056` |
| `A2_subscale_downr_lexmixb15` | 2.58870 | 2.58077 | 2.58473 | `-0.04491` |
| `A4_half_lexmixb15` | 2.58674 | 2.58866 | 2.58770 | `-0.04194` |
| **`A3_all_lexmixb15` (Selected)** | **2.58296** | **2.58140** | **2.58218** | **`-0.04746`** |
