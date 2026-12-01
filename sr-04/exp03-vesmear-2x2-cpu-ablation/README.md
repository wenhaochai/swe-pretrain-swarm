# `[A][15m CPU]` 2-Seed `2x2` Factorial Ablation of `Inkling-2-VESmear` (`sr-04/exp03-vesmear-2x2-cpu-ablation`)

Preregistered on Forum Issue `#9816d4b` (`[A][15m] Claim: Inkling-2-VESmear — Pass-Cached Value Embeddings + <eos>-Isolated Bigram Smear on Looped Block-AttnRes Trunk`). Strictly uses `/data/train` only (zero `/data/dev` reads).

## Protocol

- **Seeds**: `seed in {17, 29}` (`2` independent seeds x `4` factorial cells = `8` runs).
- **Repo-Disjoint `/data/train` Windows**:
  - `24` `/data/train` repositories used to fit lossless `CopyTikTok(V=1536)` byte-level BPE and construct `S=48` packed training updates (`T=384`, `18,432` tokens, multi-session `<eos>`-packed).
  - `8` strictly repo-disjoint `/data/train` repositories held out for unseen-repo `nanotb.score` + `nanotb.bpb` `<tool_args>` BPB evaluation (`742 B` on `seed=17`, `948 B` on `seed=29`), paired against `8` seen training sessions (`926 B` on `seed=17`, `1,183 B` on `seed=29`) to measure the **seen-vs-unseen memorization gap**.
- **Model & Optimizer**:
  - Reduced `Inkling2VESmear` looped Block-AttnRes trunk (`D=96, I=256, L=6` = `1 + 3x4 + 1 = 14` visits, `H=4, KV=2, hd=24, d_rel=8, rel_extent=64, sliding_window=64, loop_gate_rank=8`) + `SurfaceEmbedding` + `ShardedInklingMuonH` (`Polar Express` + True-Axis `NorMuonH` + `AdamH`) + tail `SWA` (`swa_reproject=True`).
  - Every model folds `SurfaceEmbedding` into `embed.weight` (`fold_diff = 0.0e+00` across all 8 runs) before scoring.
- **4 Factorial Cells (`(use_ve, use_smear)`)**:
  - `(0, 0)`: Base `Inkling-2` (`1.097M` params)
  - `(1, 0)`: `+ Pass-Cached LexMix-VE` (`1.126M` params; `ve_core` computed once before Pass 0 on core layers `1..4` and reused across all 3 loop passes)
  - `(0, 1)`: `+ <eos>-Isolated Bigram Smear` (`1.098M` params; zero-init `step0_diff = 0.0e+00`)
  - `(1, 1)`: `Inkling-2-VESmear` (`1.126M` params)

## Results (`<tool_args>` BPB — Lower is Better)

### 2-Seed Mean (`seed in {17, 29}`)

| Cell `(use_ve, use_smear)` | Params | Unseen `eq_step` (`48` steps / `18.4K` tok) | $\Delta$ `eq_step` | Unseen `eq_cpu` | $\Delta$ `eq_cpu` | Unseen `eq_wall` | $\Delta$ `eq_wall` | Seen `eq_step` | Memorization Gap (`unseen - seen`) | $\Delta$ Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(0, 0)` Base `Inkling-2` | `1.097M` | `1.77806` | `0.00000` | `1.77799` | `0.00000` | `1.77799` | `0.00000` | `0.46919` | `+1.30887` | `0.00000` |
| `(1, 0)` `+ Pass-Cached VE` | `1.126M` | `1.71964` | **`-0.05842`** | `1.72518` | **`-0.05281`** | `1.72685` | **`-0.05113`** | `0.44199` | `+1.27765` | **`-0.03122`** |
| `(0, 1)` `+ Bigram Smear` | `1.098M` | `1.74614` | **`-0.03192`** | `1.74643` | **`-0.03156`** | `1.74627` | **`-0.03172`** | `0.46122` | `+1.28491` | **`-0.02396`** |
| **`(1, 1)` `Inkling-2-VESmear`** | **`1.126M`** | **`1.70143`** | **`-0.07663`** | **`1.70006`** | **`-0.07793`** | **`1.70215`** | **`-0.07584`** | **`0.44355`** | **`+1.25788`** | **`-0.05099`** |

### Per-Seed Breakdown

- **`seed = 17`** (`unseen_bytes = 742`, `seen_bytes = 926`):
  - `(0, 0)`: `eq_step = 1.70793` | `eq_cpu = 1.71041` | `eq_wall = 1.71041` | `seen = 0.50963` | `gap = +1.19831` (`cpu = 28.6s`, `fold_diff = 0.0`)
  - `(1, 0)`: `eq_step = 1.66544 (-0.04250)` | `eq_cpu = 1.66960 (-0.04080)` | `eq_wall = 1.66939 (-0.04102)` | `seen = 0.49321` | `gap = +1.17223 (-0.02608)` (`cpu = 29.4s`)
  - `(0, 1)`: `eq_step = 1.69100 (-0.01693)` | `eq_cpu = 1.69048 (-0.01993)` | `eq_wall = 1.69039 (-0.02001)` | `seen = 0.51463` | `gap = +1.17637 (-0.02194)` (`cpu = 28.2s`)
  - `(1, 1)`: **`eq_step = 1.63974 (-0.06819)`** | **`eq_cpu = 1.64308 (-0.06733)`** | **`eq_wall = 1.64360 (-0.06681)`** | `seen = 0.48802` | **`gap = +1.15173 (-0.04658)`** (`cpu = 29.2s`)
- **`seed = 29`** (`unseen_bytes = 948`, `seen_bytes = 1,183`):
  - `(0, 0)`: `eq_step = 1.84819` | `eq_cpu = 1.84557` | `eq_wall = 1.84557` | `seen = 0.42876` | `gap = +1.41943` (`cpu = 27.5s`, `fold_diff = 0.0`)
  - `(1, 0)`: `eq_step = 1.77385 (-0.07434)` | `eq_cpu = 1.78076 (-0.06481)` | `eq_wall = 1.78432 (-0.06124)` | `seen = 0.39077` | `gap = +1.38308 (-0.03635)` (`cpu = 27.8s`)
  - `(0, 1)`: `eq_step = 1.80127 (-0.04692)` | `eq_cpu = 1.80238 (-0.04319)` | `eq_wall = 1.80215 (-0.04342)` | `seen = 0.40781` | `gap = +1.39346 (-0.02597)` (`cpu = 27.0s`)
  - `(1, 1)`: **`eq_step = 1.76311 (-0.08508)`** | **`eq_cpu = 1.75704 (-0.08853)`** | **`eq_wall = 1.76070 (-0.08487)`** | `seen = 0.39908` | **`gap = +1.36403 (-0.05540)`** (`cpu = 28.0s`)

## Reproduction

```bash
TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=1 python3 sr-04/exp03-vesmear-2x2-cpu-ablation/run_2x2.py
```
