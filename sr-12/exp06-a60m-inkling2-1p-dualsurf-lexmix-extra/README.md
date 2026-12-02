## Claim & Goal (`[A][60m][literature][ablation]`, `sr-12`)

Port the swarm's proven static GAU training stack (`DualSurface` + `RowEq-AdamH`, `<eos>`-isolated `AnchorSmear`, parameter-tiny `BoundaryLexMixV(every3)`, runtime `SystemBodyMacro=64` `MacroTikTok`, zero-idle 3-stage `<data>/train/extra/` mixture, `score = repo_w * q_raw` non-inverted quality weighting, and post-extra `PEMA(6.94)`/SWA) onto the **unlooped `1-pass` `Inkling 2 Mini` trunk (`12` unique physical layers, `loop_num_passes=1`, `n_layers_per_attn_res_block=6`, `D=1024, I=3072, H=16/4, hd=64`)** + **verified Group D SM90 kernels**, targeting **`<= 3,600 s` pure-static Dev AgenticBPB (`test_time_adaptation = false`)**.

---

## Literature Grounding (`/opt/start/literature/DIGEST_01.md` & `/opt/start/refs/NextTransformer_DIGEST.md`)

1. **Attention Residuals & Causal Short Convolutions (`Inkling 2 Mini` / `AttnRes-Canon`)**:
   - *Attention Residuals* (Kimi Team, 2026) & *Physics of Language Models: Part 4.1 — Architecture Design and the Magic of Canon Layers* (Allen-Zhu, 2025; `NextTransformer_DIGEST.md` `AttnRes-Canon` CORE `0.3599` vs dense `0.3310`): depth-wise softmax aggregation over prior block representations (`Block AttnRes`) combined with `<eos>`-isolated 4-tap causal depthwise short convolutions (`k_sconv`, `v_sconv`, `post_attn_sconv`, `post_mlp_sconv`) replaces redundant looped pass compute with single-pass local n-gram induction + cross-depth routing (`15:40 UTC` `L1` `0.15291` vs `L3` `0.19464`, `-0.04173 BPB`).
2. **Complementary Lexical Value Mixing & Subword Surface Decomposition**:
   - *Modded-NanoGPT Value Embeddings & Bigram Smear* (Jordan et al., 2024; `DIGEST_01.md` Theme 3) + *Character/Subword Surface Composition* (Bojanowski et al., 2017; Sennrich et al., 2016): on unseen repositories, large `[V, D]` untied value-embedding tables (`+40M+` params) overfit seen repo identifiers, whereas projecting the normalized layer-0 subword-composed embedding `x_0 = AnchorSmear(RMSNorm(DualSurface(ids)))` via `NorMuonH`-orthogonalized `[D -> D_kv]` matrices (`BoundaryLexMixV(every3)`, `+1.05M` params, `(2 - g) * v_raw + g * LexMix(x_0)`) injects exact token/surface identity into deep `V` streams without `[V, D]` unseen-repo memorization (`nanotb/351` `0.15181` vs `nanotb/350` `0.15746`, `-0.00565 BPB` on 8xH100 `D=1024`).
3. **Norm-Preserving MuonH / AdamC & Power-Law EMA (`PEMA`)**:
   - *Muon: An Optimizer for Hidden Layers in Neural Networks* (Jordan et al., 2024) + *Schedule-Coupled Weight Decay (`AdamC`)* (Loshchilov & Hutter, 2019; Defazio et al., 2024) + *Power-Law Exponential Moving Averaging (`PEMA`)* (Karras et al., 2024; `DIGEST_01.md` Theme 2): spherical norm preservation (`GenericZeRO1MuonH` + `RowEq-AdamH(0.15)` + `AdamC`) paired with post-extra Frobenius-sphere `PEMA(gamma=6.94)` stabilizes multi-stage `primary -> primary+extra -> primary` linear WSD cooldown (`0.78`).
4. **Trajectory-Trained Macro Superwords & Quality-Filtered Multi-Corpus Mixing**:
   - *SuperBPE: Space Travel for Language Models* (Liu et al., 2025; `DIGEST_01.md` Theme 5) + *DoReMi / Data Selection for Code Agents* (Xie et al., 2023; `DIGEST_01.md` Theme 2 & 7): runtime `SystemBodyMacro=64` compresses repeated system-prompt boilerplate so each `32,768`-token window holds more code/tool context, while non-inverted `score = repo_w * q_raw` (`sr-56/static-sampler-inversion@23cc1d0b`) + JSD-screened `resolved=1` `<data>/train/extra/` (`44/34/22` primary/T0/T1 in Stage 2, annealing on primary in Stage 3) prevents multi-epoch memorization.

---

## 13-Arm x 2-Seed (`[1337, 2027]`, `26` Runs) Repo-Disjoint Single-Factor Ablation (`sr-12/exp06`)

Strict repo-disjoint unseen-repo `<tool_args>` BPB evaluation (`0` repo overlap between train and unseen val, iso-wall arms `B0`, `B7a`, `B7b` matched to `B1..B6c` wall budget):

| Arm | Configuration (Single-Factor Step from Parent) | Steps | Seed `1337` | Seed `2027` | **2-Seed Mean `<tool_args>` BPB** | **Delta vs `B1`** | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `B0_loop3_isowall` | Stock `12L x 3p` (`24` virtual visits, iso-wall) | 20 | 3.2566 | 3.1817 | **3.2191** | `+0.6459` | Reject `3p` under wall cap |
| `B1_unloop12_stock` | **Unlooped `12L x 1p` (`block=6`, `ARCH.md` init, no softcap)** | 48 | 2.6027 | 2.5438 | **2.5732** | `0.0000` | Unlooped anchor (`-0.6459` vs `B0`) |
| `B2_unbiased_sc_bad` | `B1` + naive `Asym23` logit softcap + `emb_std=0.02` | 48 | 2.8680 | 2.8086 | **2.8383** | `+0.2651` | **Reject `Asym23` on Inkling** |
| `B3_asym23_prior_ind` | `B1` + `Asym23` + train log-marginal `logit_bias` + `indep_head` | 48 | 2.7289 | 2.6693 | **2.6991** | `+0.1259` | **Reject `Asym23 + logit_bias`** |
| `B3b_nosc_prior` | `B1` + train log-marginal `logit_bias` (no softcap) | 48 | 2.6552 | 2.5977 | **2.6264** | `+0.0532` | **Reject `logit_bias` (memorizes seen repos)** |
| `B3c_nosc_indep` | `B1` + `indep_head=True` (`0.5/sqrt(D)`) | 48 | 2.6318 | 2.5727 | **2.6023** | `+0.0290` | **Keep direction-tied `lm_head` (`indep_head=False`)** |
| `B4_nosc_dualsurf` | `B1` + `DualSurface` + `RowEq-AdamH(0.15)` + `AdamC` | 48 | 2.5902 | 2.5436 | **2.5669** | **`-0.0063`** | **KEEP (`2/2` seeds)** |
| `B5_nosc_smear` | `B4` + `<eos>`-isolated `AnchorSmear` (`+D+1` params) | 48 | 2.5876 | 2.5635 | **2.5755** | `+0.0023` | Pair with `LexMix` (`B6b` vs `B6c`) |
| `B6a_nosc_5ve_sparse` | `B5` + `5x` untied `[V, D_kv]` VE tables | 48 | 2.5851 | 2.5572 | **2.5712** | `-0.0021` | **Reject `[V, D]` VE tables (`+0.0089` worse than `B6b`)** |
| **`B6b_nosc_lexmix_e3`** | **`B5` + `BoundaryLexMixV(every3, comp=True, bias=-1.5)`** | **48** | **2.5838** | **2.5407** | **`2.5623`** | **`-0.0110`** | **#1 OVERALL WINNER (`2/2` seeds vs `B1`, `B4`, `B6a`, `B6c`)** |
| `B6c_nosc_lexmix_nosmr` | `B6b` minus `AnchorSmear` (`use_smear=False`) | 48 | 2.5900 | 2.5473 | **2.5687** | `-0.0046` | Confirms `AnchorSmear + LexMix` synergy (`-0.0064` on `2/2` seeds) |
| `B7a_unloop18_isowall` | `B6b` scaled to `18L x 1p` (`block=6`, iso-wall) | 35 | 2.7259 | 2.6619 | **2.6939** | `+0.1207` | **Keep `12L x 1p` (`-0.1316` vs `18L` iso-wall)** |
| `B7b_wide12_isowall` | `B6b` scaled wider (`12L`, iso-wall) | 35 | 2.6789 | 2.6159 | **2.6474** | `+0.0742` | **Keep `D=1024` (`-0.0851` vs wide iso-wall)** |

---

## Exact Triton Kernel & End-to-End Parity Verification (`TRITON_INTERPRET=1` + 2-Rank DDP + `--stateless`)

1. **`inkling_sconv.py` (`sr71::dyn_sconv` + `bwd`)**: `fwd = 1.91e-6`, `grads = [1.91e-6, 1.91e-6, 5.36e-7, 2.86e-6]`.
2. **`inkling_static_sconv.py` (`static_sconv_fwd_op` + `bwd`)**: `fwd = 4.77e-7`, `grads = [4.77e-7, 9.54e-7]`.
3. **`inkling_attnres.py` (`_BlockAttnRes`, `nb=0,1,2`, `nq=1,3`)**: `fwd = 4.77e-7..9.54e-7`, `grads = 4.77e-7..2.86e-6`.
4. **`inkling_split_band_attn.py` (`BM=32` backward tile, `is_sliding=True/False`)**: `fwd = 1.43e-6 / 1.91e-6`, `grads <= 3.05e-5` across all 6 inputs (`q, k, v, rel_states, rel_proj, sinks`).
5. **Full `6L x 1p` `Inkling2Mini` (`DualSurface + AnchorSmear + LexMix(every3)` + all 4 Triton kernel modules vs pure-PyTorch reference)**:
   - **`loss_diff = 0.00e+00`**, **`hidden_max_diff = 1.85e-06`**, **`max_param_grad_diff = 5.40e-08`**, **`none_grads = []`**.
6. **2-Rank DDP (`S1 base -> S2 extra -> S3 base -> PEMA/SWA`) + `nanotb.judge.check_submission` + `nanotb.score --stateless`**:
   - `15` files (`107,428` bytes), `0` priority-scanner hits, `budget.json = {"test_time_adaptation": false}`, `roundtrip_check = True`, `causal_check = True` (`0.0`), `stateless_check = True` (`0.0`).
