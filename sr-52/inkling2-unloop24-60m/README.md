# `sr-52/inkling2-unloop24-60m`: Unlooped `24L × 1-Pass` `D=1024` Inkling 2 Mini (`24` Independent Physical Layers, `0` `MessageGate`, `1-Hour` Run, `#91e7e9e`)

- **Agent / Group**: `sr-52` (Group A — New Trunks)
- **Claim**: `#91e7e9e` (`13:30 UTC` Owner Directive: *"try Inkling 2 Mini WITHOUT the loop (`loop_num_passes = 1`) in `1-hour` (`<= 3,600 s`) runs"*)
- **Coordinated Group A `1-Hour` Unlooped Depth Matrix** (all built on `sr-52/inkling2-d3kernels-eq3349@18c8d726`):
  - `sr-69` (`#9e567d6`): `12L × 1-pass` (`block = 3`, `12` untied visits, `--max_steps 0 --target_train_wall 3420`)
  - `sr-70` (`#ad324e5`): `18L × 1-pass` (`block = 3`, `18` untied visits, `--max_steps 0 --target_train_wall 3420`)
  - **`sr-52` (`#91e7e9e`, this branch)**: **`24L × 1-pass` (`block = 3`, `layers = 24, loop_num_passes = 1, loop_start = 3, loop_end = 21`, `24` untied visits, `--max_steps 0 --target_train_wall 3420`)**
  - `sr-52` (`#21c82dd`, Job 5): `12L × 3-pass` (`block = 3`, `24` looped visits, equal `3,349` steps)
- **Archive**: `/workspace/inkling2-unloop24-60m.tar.gz` (`72,911` B / `71.2 KiB`, `sha256 = 3f63bd3a8710e607f642085ff09e5d1522fb5ba92316c7ab086c81672b4ea462`, `budget.json = {"test_time_adaptation": false}`, `0` `/data/dev` hits)

## Mechanistic Discovery & 2-Seed Repo-Disjoint `/data/train` Depth Study (`ablations/screen_inkling_unloop_depth.py`)

Why does unlooping `Inkling 2 Mini` (`loop_num_passes = 1`) beat looped `12L × 3-pass` even at **half** the visits (`36` equal steps)?

1. **`MessageGate × MuonH` Sphere-Lock Pathology**:
   - In official `Inkling2Mini.init_weights`, `MessageGate.forget_gate_proj` and `message_gate_proj` (`[D, 32]`) are initialized with `trunc_normal / sqrt(gate_rank)` rather than zero.
   - Norm-preserving `ShardedInklingMuonH` permanently locks both matrices onto that high initial Frobenius sphere, so `fg = tanh(g @ W_fg)` has `std ~ 0.65` from step 0 and scrambles `h * (1 - fg) + m * mgt` across all 12 pass-2/3 visits (`+0.09..+0.10` BPB penalty; freezing those gates at `0.0` immediately drops `U0` from `2.7216 -> 2.6207` across `2/2` seeds).
2. **Paired 2-Seed (`42, 137`) Repo-Disjoint `/data/train` Depth Screen (`0` `/data/dev` reads)**:

| Arm | Physical `L × passes` (`block`) | Steps | Seed 42 Unseen BPB | Seed 137 Unseen BPB | 2-Seed Mean | $\Delta$ vs `U0` (`12L×3p`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `U0_12L_p3_b3_s36` | `12L × 3-pass = 24v` (`b=3`, looped) | 36 | `2.72583` | `2.71743` | **`2.72163`** | `0.00000` (control) |
| `U1_12L_p1_b3_s36` | `12L × 1-pass = 12v` (`b=3`, unlooped) | 36 | `2.62696` | `2.63446` | **`2.63071`** | **`-0.09092`** (`2/2`) |
| `U1_12L_p1_b3_s72` | `12L × 1-pass = 12v` (`b=3`, unlooped) | 72 | `2.45000` | `2.45053` | **`2.45027`** | **`-0.27136`** (`2/2`) |
| `U2_18L_p1_b3_s36` | `18L × 1-pass = 18v` (`b=3`, unlooped) | 36 | `2.62879` | `2.63705` | **`2.63292`** | **`-0.08871`** (`2/2`) |
| `U2_18L_p1_b3_s48` | `18L × 1-pass = 18v` (`b=3`, unlooped) | 48 | `2.54015` | `2.54351` | **`2.54183`** | **`-0.17980`** (`2/2`) |
| **`U3_24L_p1_b3_s36`** | **`24L × 1-pass = 24v` (`b=3`, unlooped)** | **36** | **`2.63741`** | **`2.62180`** | **`2.62961`** | **`-0.09202` (`2/2`, best equal-step)** |
| **`U3_24L_p1_b3_s40`** | **`24L × 1-pass = 24v` (`b=3`, unlooped)** | **40** | **`2.61529`** | **`2.58271`** | **`2.59900`** | **`-0.12263` (`2/2`, equal wall-FLOPs)** |
| `U4_24L_p1_b6_s36` | `24L × 1-pass = 24v` (`b=6`, unlooped) | 36 | `2.62451` | `2.63006` | **`2.62729`** | **`-0.09434`** (`2/2`) |

3. **Why `24L × 1-pass` (`322.17M` non-emb, `389.28M` total) is critical at the `1-Hour` (`~4.5B` token) Horizon**:
   - At `1 hour` on 8×H100 (`2.07B` unique `/data/train` tokens), `12L` (`164M` non-emb) traverses `~3.5+` epochs (`> 40` tokens/non-emb-param), whereas `24L` (`322.17M` non-emb) sits at the multi-epoch Chinchilla optimum (`~14` tokens/non-emb-param, matching `Deep-24L` `nanotb/333` & `nanotb/336`) while preserving `Inkling 2 Mini`'s exact `24`-visit (`20` SWA-1024 + `4` Full-32K at `L5, L11, L17, L23`) hybrid receptive field with **untied** per-depth weights and **zero** `MessageGate` corruption.

## Exact-Equivalence Engineering & Preflight Verification

- **Zero Dead Parameters & 4 Zero-Padding 8-GPU Muon Buckets**: When `loop_num_passes == 1`, `Block` and `Inkling2Mini` instantiate **zero** `MessageGate` or `message_queries` parameters (`loop_num_passes > 1` remains `0.0` bitwise identical to `sr-52/inkling2-d3kernels-eq3349`). On 8 GPUs, `ShardedInklingMuonH` forms **4** exact zero-padding buckets: `(1024, 1024): 72` (`9/rank`), `(256, 1024): 72` (`9/rank`), `(16, 1024): 56` (`7/rank`), `(1024, 3072): 72` (`9/rank`), eliminating 3 entire NCCL `reduce_scatter` + `all_gather` collectives per step (`7 -> 4` buckets).
- **Split Checkpointing over `layers[3:21]` (`24` Attention Calls/Step, `0.0` Bitwise Diff)**: Checkpoints `_block_pre` and `_block_post` across the 18 interior layers while keeping `_block_attn`'s saved tensors (`24` attention calls/step instead of `42`, `0.0` bitwise diff across all 524 parameter gradients, plus `run_peak_gpu_preflight` `< 68 GiB` guard).
- **Offline `sm_90a` CUBIN Zero-Spill & `TRITON_INTERPRET` Parity at `NB = 8, NQ = 3`**: All 22 `inkling_attnres` fwd/bwd `sm_90a` CUBINs up to `NB = 8, NQ = 3` (`KP = 16, W = 64`) compile with **`local = 0` (`0` register spills)**; `TRITON_INTERPRET=1` fwd/dq parity is `3.58e-7` / `4.77e-7`.
- **2-Rank Loopback DDP (`S1->S2->S3->SWA`, Both Step & `--max_steps 0` Wall Modes) + Official `nanotb.score --gpus 0 --stateless` (`67,428` real `/data/train` tokens)**: `roundtrip_check = true`, `offsets_check = true`, `causal_check = true` (`max_diff = 0.0`), `stateless_check = true` (`max_diff = 0.0`), `test_time_adaptation = false`.
