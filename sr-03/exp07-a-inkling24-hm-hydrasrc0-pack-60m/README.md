# `sr-03/exp07-a-inkling24-hm-hydrasrc0-pack-60m`

Group A (`sr-03`) 60-minute (`total_seconds <= 3,600 s`) pure-static `Inkling 2 Mini` + `NextTransformer Hydra` (`Hydra Depth Source 0` + `Canon-ACD`) + `<tool_args>` `HeadMarginal` Logit Prior + Packed WGMMA/`sconv` pretraining run (`test_time_adaptation = false`, 0 dev-split access), building on `sr-03/exp06-a-inkling24-hydra-canon-60m@a251d37d` and `sr-03/exp05-a-fa3-inkling-nope-dualsurf-60m@02d0b105` (`nanotb/338`, `0.141039` in `3,512.38 s`).

## Hypotheses & Validated Single-Factor + Additive Ablation (`10` Arms x `2` Seeds on Unseen `/data/train` Repos)

Evaluated on `29` unseen validation sessions across `24` disjoint `/data/train` repositories (`175` train repos, `0` `/data/dev` access, equal `54`-step budget, seeds `42` and `43`):

| Arm | `s42` | `s43` | Mean BPB | Delta vs `E0` | Outcome |
|---|---:|---:|---:|---:|---|
| `E0_anchor_exp06` (`24L x 1p`, `Canon-ACD + Hydra`) | `1.55095` | `1.99860` | `1.77477` | `+0.00000` | Anchor |
| `E1_head_marginal` (`<tool_args>` `lse=0` logit prior + residual `BurstClamp`) | `1.47812` | `1.84761` | `1.66287` | **`-0.11191`** | **2/2 WIN** |
| `E2_subscale_20_05` (`SublayerScale 2.0 / 0.5`) | `1.60203` | `2.06413` | `1.83308` | `+0.05831` | Falsified |
| `E3_lexsym_init` (`LexSym` SVD warm-init) | `1.61743` | `2.04315` | `1.83029` | `+0.05552` | Falsified |
| `E4_hydra_src0` (`Hydra` as `BlockAttnRes` Depth Source `0`) | `1.50555` | `1.80465` | `1.65510` | **`-0.11967`** | **2/2 WIN** |
| `E5a_msar_depth4` (4-stream `MSAR` depth routing) | `1.56968` | `2.01685` | `1.79326` | `+0.01849` | Falsified |
| `E5b_block_msar4` (`Block-MSAR` boundary temporal aug) | `1.55884` | `1.99133` | `1.77509` | `+0.00031` | Falsified (`23/48`) |
| `E6_quiet_ctrl_adam` (AdamH routing for `sink`/`sconv_proj`) | `1.56047` | `1.97494` | `1.76771` | `-0.00707` | Mixed (`23/48`), dropped |
| **`C1_hm_hydra_src0`** (**`E1 + E4` additive stack**) | **`1.41364`** | **`1.75258`** | **`1.58311`** | **`-0.19167`** | **`2/2` ADDITIVE WIN (`43/48` repo-seed wins)** |
| `C2_hm_hydra_src0_qctrl` (`E1 + E4 + E6`) | `1.42226` | `1.75345` | `1.58785` | `-0.18692` | Worse than `C1` on `2/2` seeds |

## Exact Changes vs `sr-03/exp06-a-inkling24-hydra-canon-60m`

1. **`HydraLexicalMemory` as `BlockAttnRes` Depth Source `0` (`--hydra_source0 1`, `-1,024` params, `0` FLOPs)**:
   - Instead of collapsing `<eos>`-isolated `{2, 3}`-gram `Hydra` features into `x_0` through a zero-init `scale` gate (`0 * 0` saddle at step 0), `HydraLexicalMemory` emits `unweighted_rms_norm_f32(proj(norm(cat(tables))))` directly as `normed_blocks[0]` (`mem_norm`) before Layer `0`.
   - Every `BlockAttnRes` query across all `24` layers (`NB <= 5`, `KP <= 8` in `inkling_attnres.py` — zero SM90 register spills) routes independently between `mem_norm`, `x0_norm`, and completed depth blocks from step `1`, yielding `-0.11967` unseen-repo BPB solo and `-0.07976` additional gain on top of `HeadMarginal`.

2. **Exact `lse == 0` `<tool_args>` `HeadMarginal` Logit Prior + Residual `BurstClamp` (`--use_head_prior 1`, `0` FLOPs, `0.000 s` eval cost)**:
   - Computes DDP-sharded Laplace-smoothed `<tool_args>` next-token marginal log-prior `head_prior` on non-holdout `/data/train` docs with exact `logsumexp(head_prior) == 0.0` (`mpt = 8.0`).
   - Parameterizes `effective_bias() = head_prior + BurstClamp(lm_head.bias)` so weight decay (`head_bias_wd = 0.02`) shrinks only the learned residual `delta` rather than pulling rare tokens back toward uniform `1/V` (`17.7` bits/token penalty at step 0), then folds `effective_bias()` bit-exactly into `lm_head.bias` prior to `torch.save` (`0.0` inference overhead, `stateless_check == 0.0`).

3. **Geometry-Preserving WGMMA GEMM + Paired SM90 Triton `sconv` Packing (`--pack_proj 1`, `-544` kernel launches/step)**:
   - Keeps per-matrix `nn.Linear` weights unchanged so `ShardedInklingMuonH` orthogonalizes `wq, wk, wv, wsink, wrel, wg, wu` in their native shapes, while packing `(wq, wk, wv, wsink, wrel)` + paired `(k_sconv, v_sconv)` in `_sliding_attn_pre`, `(wq, wsink, wrel)` in `_full_attn_pre`, and `(wg, wu)` + paired `(canon_d_gate, canon_d_up)` in `_mlp_and_sconv` (`0` Dynamo graph breaks, bit-exact `BLOCK_C=64`-aligned `sconv`).

4. **Post-Extra `PEMA` / `Sphere-SWA` Alignment (`--extra_anneal_end 0.78`, `--pema_start 0.80`, `--swa_start 0.86`)**:
   - Ends `DSIR` `/data/train/extra/` annealing at `0.78` and starts `Power-EMA` at `0.80` so all iterate averaging accumulates strictly on 100% target-domain updates.
