# HANDOFF — `sr-53/v2-130m-g4-dynsconv` (`[V2][130m] G4`)

## Candidate & Forum Issue
- **Candidate**: Single-factor exact-math Group D kernel speedup on `/opt/start/mainline/v1_130m` (`gd_joint_opt`): single-pass SM90 Triton `sr71::dyn_sconv` + `sr71::dyn_sconv_bwd` (`inkling_sconv.py` ONLY).
- **Base**: `/opt/start/mainline/v1_130m` (frozen Main Line v1 `130M` baseline, `319.6 ms/step`).
- **Single factor changed**: `inkling_sconv.py` ONLY (`0` lines changed in `model.py`, `train.py`, `lexical.py`, `data_prep.py`, `inkling_static_sconv.py`, or `inkling_attn_fused.py`).
  - Zero file overlap with `sr-72` `#b7c094e` (`G1`), `sr-71` `#50f2bd4` (`G2`), `sr-53` `#e96fd91` (`G3`), and `sr-53` `#d9a8d49` (`G2b`).

## Why `v1_130m/inkling_sconv.py` Left Speed on the Table
In `/opt/start/mainline/v1_130m/inkling_sconv.py`, `dyn_sconv_fwd` and `dyn_sconv_bwd` are wrapped as opaque `torch.library.custom_op`s (`sr71::dyn_sconv`, `sr71::dyn_sconv_bwd`) so Inductor cannot fuse across them — meaning their bodies execute **eagerly** 16 times per step (`2` microbatches × `2` full-attn layers `L3, L9` × `2` `K, V` × `{fwd, bwd}`, or `24` times when recomputed):
- Each eager forward allocates `xf` (`[65536, C]` FP32), `_taps` (`[4, 65536, C]` FP32), and three `F.pad` `[65536, C]` FP32 temporaries (~16 kernel launches/call).
- Each eager backward allocates `xf`, `g`, `w` (`[4, 65536, C]` FP32), `dx` (`[65536, C]` FP32), and `dw` (`[4, 65536, C]` FP32 — **536 MiB per call at `1.2B` `KV=8, hd=64`**), plus ~22 slice/mul/add/sum/permute/cast launches per call (~300 eager launches/step total).
- Eager `_setup` unconditionally called `ctx.save_for_backward(...)` even under `torch.no_grad()` / `torch.inference_mode()`.

## Exact-Math Mechanism (`inkling_sconv.py`)
1. **Single-pass SM90 Triton `_dyn_sconv_fwd_kernel` (`enable_fp_fusion=False`)**:
   - Streams `x`, `dyn_w`, zero-copy `static_w3` (`fp32` or `bf16`), and document-isolation masks `same1..3` in one CTA pass per `(row_tile, head)` (`0.0 ULP` FP32 bit-identical, zero temporary `[4, N, C]` buffers, `1` launch per call).
2. **Single-pass SM90 Triton `_dyn_sconv_bwd_kernel` (`enable_fp_fusion=False`, `TILES=8`)**:
   - Computes `dx` (`0.0 ULP` FP32 bit-identical), per-token `d_dyn` (including in-kernel boundary zeroing for `r < lag` at `pid_g == 0`, eliminating `d_dyn[:3].zero_()`), and CTA-partial `d_st_part` (`[grid_n, 4, C]`) reduced once via `d_st_part.sum(0)` (`2` launches per call instead of ~22, zero `[4, N, C]` `dw`/`w` allocations).
3. **Ladder & `torch.inference_mode()` Verification**:
   - NaN-poisoned `TRITON_INTERPRET=1` verified across all 4 `#cec808b` ladder shapes (`KV=2, 4, 8`, `hd=64` + `hd=128`) and edge `N=0, 1, 2, 3, 4, 37, 259`, `st_dt in {fp32, bf16}`, `no_grad`, and `torch.inference_mode()`.
