# `sr-37/exp16-b140m-inkling2-1pass-wide12-holo-canond-blex-v8`

Group B Pure-Static (`budget.json = {"test_time_adaptation": false}`, `prio=31` fast-lane `2.4h` / `target_train_wall=8520s`) upgrading `exp15` (`Wide-12L x D=1536` HoloDual + NoReset + BoundFull + Orthonormal DCT32 FA3 + `x0_mlp_scale=0.08` + Group B `v8`) with our two 2/2-seed CRN-verified zero-pad architectural wins: **Zero-Extra-VRAM Fused `Canon-D + Softcap-SwiGLU`** (`canon_lr_scale=3.0`) and **`BoundaryLexMixV`** (`fast_adam_lr_scale=2.0`).

## Paired 2-Seed Unseen-Repo CPU CRN (`/data/train` only, lower is better)
| Arm | Seed 101 | Seed 202 | Mean Arg NLL | Delta vs `exp15` | Wins |
|---|---:|---:|---:|---:|---:|
| `A0_exp15` (`Wide-12L HoloDual + x0_mlp + v8`) | 4.34407 | 4.27618 | 4.31013 | +0.00000 | — |
| `A1_canond` (`+ Canon-D, lr=3x`) | 4.28677 | 4.21268 | 4.24973 | -0.06040 | 2/2 |
| **`A2_canond_lex` (`+ Canon-D + BoundaryLexMixV`)** | **4.28437** | **4.19815** | **4.24126** | **-0.06887** | **2/2** |
| Rejected: `Full-32K XSA` (`+0.00459` vs `C1`), `Boundary MSAR-12` (`+0.05998` vs `A2` on HoloDual) | — | — | — | regressed | 0/1 |

## Architecture & Kernels (`471.04M` total / `370.34M` non-embed, `0` added MuonH pad)
- **Unlooped `Wide-12L x 1-pass` `Inkling 2 Mini`** (`D=1536, I=4608, H=24, KV=4, hd=64`, `0` loops).
- **Zero-Extra-VRAM Fused `Canon-D + Softcap-SwiGLU`** (`inkling_canond_swiglu.py`, `use_mlp_canon=1`, `canon_lr_scale=3.0`): 4-tap unit-anchor `<eos>`-isolated causal depthwise conv on packed `[N, 2*I]` `gate+up` fused into Softcap-SwiGLU (`0.00 GiB` extra activation VRAM, single-pass shift-register backward, zero atomics, contiguous `@register_fake`, `fullgraph=True` `torch.compile` verified).
- **`BoundaryLexMixV`** (`use_blexmixv=1`, `fast_adam_lr_scale=2.0`): adds 8 `ve_proj` `(256, 1536)` matrices across the 8 non-boundary layers (`(1536, 256)` MuonH bucket `24 -> 32 = 4x8`, **0% added pad**).
- **`HoloDual` + `NoReset` + `BoundFull [L3, L9]` + Orthonormal `DCT32` Fourier 3-Band FA3 + `x0_mlp_scale=0.08` + WGMMA `_packed` + `prepare_cuda_eval()`**.
- **Full Group B `v8` Stack**: `T3` Split-LS + `AOG-zero` + `SWEET_W48` + `PropExact(0.05)` + `orphan_damp` + `DualSurface` + `RowEq-AdamH(0.15)` + `args_only_hb_grad=1` + `PEMA(6.94)/SWA` + `J8` + `2-lag id_inv_tau` + Extra Streamer v6 + `retok_max_s=240s`.
