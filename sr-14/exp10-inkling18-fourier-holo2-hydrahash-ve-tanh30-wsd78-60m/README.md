# `sr-14` `exp10`: `18L x 1024D` Unlooped Inkling 2 Mini + `IsoNormFourierFA3` + `HoloDual(0.85, 0.96)` + `HydraHash(8192)` + `Full-32K TokenVE=[3,9,15]` + `"tanh30"` Softcap + `WSD(0.78)` + `Extra-ArgBo2`

## Overview
- **Campaign**: `nanotb (public)` `speedrun` (`Dev AgenticBPB <= 0.100`, 1-hour bucket target `<= 3,600 s`, pure causal from-scratch, runtime `--data`-derived rules only, zero `/data/dev` reads, `test_time_adaptation = false`).
- **Trunk**: Faithful 1-pass **Inkling 2 Mini** (`loop_num_passes=1`, `L=18`, `D=1024`, `I=3072`, `H=16`, `KV=4`, `hd=64`, `d_rel=16`, `rel_extent=1024`, `n_layers_per_attn_res_block=3`, `ar_reset_boundary=True`, `V=32,768`, `338.59M` total parameters; `56` `(1024, 1024)` Muon matrices -> `56 % 8 == 0` zero Newton-Schulz rank padding; `NB = 7 <= 7` -> `kp = 8` zero SM90 register spills in `inkling_attnres`).

## 3-Seed Unseen-Repo `/data/train` `<tool_args>` BPB Ablations (`0` Dev-Split Access)

Evaluated strictly on held-out unseen `/data/train` repositories (`seeds = 1337, 2027, 3141`):

| Arm | Mean `<tool_args>` BPB | Delta vs `E0` | `syn` BPB | `cpy` BPB | Seed Wins |
|---|---:|---:|---:|---:|---:|
| `C0_exp09_ctrl` (`tile` + `asym23` + `msar12` + `blexmix_v`) | `1.7263` | `+0.0635` | — | — | — |
| `E0_reset1_hash` (`FourierFA3` + `reset1` + `HydraHash(8192)` + `tanh30`, `blexmix_v=0`) | `1.66278` | `+0.00000` | `0.89506` | `2.18741` | baseline |
| `E1_reset1_hash_holo2` (`+ HoloDual(0.85, 0.96)`, `56` sq matrices = `0%` Muon pad, `NB=7`) | **`1.63948`** | **`-0.02330`** | `0.87901` | `2.15915` | **`3/3`** |
| `E2_reset1_hash_ve` (`+ TokenVE=[3,9,15]` without `HoloDual`) | `1.66709` | `+0.00431` | `0.90465` | `2.18812` | `1/3` |
| **`E3_reset1_hash_holo2_ve` (`+ HoloDual(0.85, 0.96)` + `TokenVE=[3,9,15]`, SELECTED)** | **`1.63192`** | **`-0.03086`** | **`0.88151`** | **`2.14472`** | **`3/3` (and `3/3` vs `E1`)** |

## Key Architectural, Schedule, and Systems Advances over `exp09`
1. **All-18-Layer `IsoNormFourierFA3` (`near=64, freqs=32`, `inkling_fourier_attn.py`)**: Replaces 16-block tiled Triton SWA with exact 1-block `[0, 64)` Triton + orthonormal DCT-II `[64, 1024)` 65-dim FlashAttention-3 + `[1024, 32768)` 64-dim FlashAttention-3 merged in FP32 online LSE (`~375-420 ms/step` on 8xH100).
2. **Super-Additive Depth-Source & Global-Retrieval Triad (`Reset1 + HydraHash + HoloDual + Full-32K TokenVE`)**:
   - `ar_reset_boundary=True` preserves crisp block-summary gradients across 18 unlooped layers (`3/3` win over `ar_reset_boundary=False`).
   - `PrimeHashedHydraMemory(8192)` injects exact local `{2, 3}`-gram token identity into `BlockAttnRes` source 0, eliminating `BoundaryLexMixV` interference.
   - `HoloDual` (`gammas=(0.85, 0.96)`) injects `<eos>`-isolated medium-horizon (`~7..25` token) semantic state into `BlockAttnRes` while rounding `(1024, 1024)` Muon parameter count from `54` (`2` pad) to `56` (`0` pad, `0.00 ms` extra PolarExpress compute) and keeping `NB = 7 <= 7`.
   - Untied Gated `TokenVE` on Boundary-Aligned Full-32K layers `[L3, L9, L15]` (`0` GEMMs, `<0.15 ms/step`) supplies exact long-range lexical value identity (`cpy` BPB `2.18741 -> 2.14472`, `3/3` seeds over both `E0` and `E1`).
3. **`"tanh30"` Pre-Bias Logit Softcap + `WSD(wsd_decay=0.78)` + Active `Extra-ArgBo2` Stream**:
   - `"tanh30"` softcap eliminates asymmetric positive logit saturation on rare copied identifiers.
   - `wsd_decay=0.78` (`stable_end=0.22`) places `[0.77, 1.00]` `PEMA(2.50)` / `Sphere-SWA` inside the low-LR convergence valley.
   - `extra_min_pass=0.0`, `extra_start_frac=0.06`, `extra_p_max=0.32`, `extra_anneal_end=0.76`, `extra_arg_bo2=1` eliminates the silent `extra_min_pass=0.85` zero-extra trap with `pyarrow` C++ gzip streaming and surplus-guarded Cross-Window `<tool_args>` Tournament-2 selection, flushing to `100%` primary `train` before `PEMA`/`SWA`.
   - Per-rank `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, and `CUDA_CACHE_PATH` isolation eliminates multi-rank NVRTC/Triton race conditions.
