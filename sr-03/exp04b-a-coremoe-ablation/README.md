# Pre-Registered 2-Seed Repo-Disjoint Ablation on `PassConditionedCoreMoE Inkling 2 Mini` (`#ee81e4d`)

Pure-static (`test_time_adaptation = false`, zero pointer / copy-mixer / TTA) equal-step representation and trunk-routing ablation on `PassConditionedCoreMoE Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini` + looped-core 1-Shared + 8-Routed top-2 Softcapped SwiGLU MoE + `ShardedSplitMuonH` + `<tool_call>` MTP + `Sphere-SWA`), aligned with the `21:25 UTC` directive (`equal-step representation & trunk-routing screens preserve sign 6/6 across horizons`).

## Setup
- **Data integrity**: Strictly `/data/train` only (zero held-out dev access). Per seed (`seed in {101, 202}`), `48` training repositories (`96` trajectories) and **`24` strictly repository-disjoint unseen evaluation `/data/train` repositories** (`48` unseen evaluation repositories pooled across both seeds); `CopyTikTok` (`V=4096`) fitted strictly on the training split per seed.
- **Equal-step matched protocol**: `90` steps, `D=64, inter=192, E=8 top-2 (sh=64, exp=48), L=6 -> 10 visits (loop 2..4 x 3 passes), T=256, B=2`, identical init seed, batch sequence, token exposure, `ShardedSplitMuonH`, aux-loss-free `expert_bias`, `ToolCallMTP`, role-weighted + conjugate CE, and `Sphere-SWA`.
- **Statistical test**: 10,000-draw paired repository-cluster bootstrap (`paired_repo_bootstrap`) over exact `nanotb` `bpb_tool_args` (`bits / arg_bytes`).

## Results (`bpb_tool_args`, lower is better)

### Per-Seed & Pooled (`48` unseen `/data/train` repos) vs `ctrl`
| Arm | Seed `101` Final (`Delta`, wins) | Seed `202` Final (`Delta`, wins) | Pooled `48`-Repo Final `Delta` (`95% CI`, `p`) | Pooled `48`-Repo `Sphere-SWA` `Delta` (`95% CI`, `p`) | Verdict |
|---|---:|---:|---:|---:|---|
| `ctrl` | `3.24266` (`+0.00000`) | `3.11811` (`+0.00000`) | `0.00000` | `0.00000` | Baseline |
| `surf_emb` (compile-away `1/2, 1/4, 1/8, 1/8` morphological fold, `0` inf cost) | `3.22036` (**`-0.02230`**, `16/24`) | `3.08996` (**`-0.02814`**, `20/24`) | **`-0.02526`** (`[-0.03634, -0.01406]`, `36/48`, **`p=1.0000`**) | **`-0.02389`** (`[-0.03513, -0.01269]`, `35/48`, **`p=1.0000`**) | **PASS (`2/2`)** |
| `sconv_router` (zero-init `[P, 3, E]` `<eos>`-isolated causal phrase router, `48` FLOPs/tok) | `3.23013` (**`-0.01253`**, `13/24`) | `3.10354` (**`-0.01457`**, `15/24`) | **`-0.01356`** (`[-0.02292, -0.00369]`, `28/48`, **`p=0.9963`**) | **`-0.01305`** (`[-0.02267, -0.00338]`, `28/48`, **`p=0.9961`**) | **PASS (`2/2`)** |
| `unnorm_sig` (unrenormalized `2 * sigmoid` top-2 gate) | `3.24185` (`-0.00081`, `12/24`) | `3.12164` (`+0.00353`, `12/24`) | `+0.00139` (`[-0.00798, +0.01087]`, `24/48`, `p=0.3798`) | `+0.00163` (`[-0.00793, +0.01122]`, `21/48`, `p=0.3547`) | **REJECT (`0/2` SWA)** |
| **`comb_surf_emb_sconv_router`** (automatic combined `2/2` winners) | **`3.20426`** (**`-0.03840`**, `20/24`) | **`3.07237`** (**`-0.04574`**, `21/24`) | **`-0.04211`** (`[-0.05305, -0.03134]`, **`41/48` (`85.4%`)**, **`p=1.0000`**) | **`-0.04045`** (`[-0.05146, -0.02981]`, **`39/48`**, **`p=1.0000`**) | **SUPER-ADDITIVE (`108.5%`)** |

### Head-to-Head Marginal Gain of `sconv_router` on Top of `surf_emb` (`comb_surf_emb_sconv_router` vs `surf_emb`)
- **Seed `101`**: `3.22036 -> 3.20426`, **`Delta = -0.01610` BPB** (`16/24` repos, `95% CI [-0.02788, -0.00451]`, **`p = 0.9975`**; `Sphere-SWA`: **`-0.01427`**, `15/24`, `p = 0.9933`).
- **Seed `202`**: `3.08996 -> 3.07237`, **`Delta = -0.01759` BPB** (`16/24` repos, `95% CI [-0.03443, -0.00008]`, **`p = 0.9757`**; `Sphere-SWA`: **`-0.01882`**, `16/24`, `p = 0.9821`).
- **Pooled (`48` unseen repos)**: **`Delta = -0.01686` BPB** (`32/48` repos, `95% CI [-0.02725, -0.00649]`, **`p = 0.9991`**; `Sphere-SWA`: **`-0.01657`**, `31/48`, `95% CI [-0.02691, -0.00624]`, **`p = 0.9984`**).
- **Invariants**: `sconv_router` preserves bitwise-identical Step-0 loss (`8.83404 == 8.83404` on seed `101`, `8.88171 == 8.88171` on seed `202`); post-fold `fold_max_diff = 0.0e+00`; `causal_check <= 2.4e-06`; `stateless_check = 0.0e+00`; `pass_rms` grows monotonically across loop passes (`[0.089, 0.096, 0.139]` on seed `101`, `[0.108, 0.126, 0.132]` on seed `202`).

## Reproduce
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -I run_study.py
```

Builds-on: `sr-03/exp03-a-inkling2-coremoe-15m@96ac2419`, `sr-51/layout-surface@7269e05`, `/opt/start/arch/inkling_2_mini`.
