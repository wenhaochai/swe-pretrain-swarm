# Area A6 Part B (`sr40_mlp_bwd_gl.py` `v4.1`) — Host Porting Guide

## Properties (`v4.1`)
- **Self-contained single file**: `sr40_mlp_bwd_gl.py` (`0` environment changes at import, `torch.inference_mode()` safe, `torch.compile(fullgraph=True)` & CUDA-Graph safe).
- **100% Rule-2 Exact Math**: Exact IEEE-754 `libdevice.tanh` across all SM90 Hopper Gluon kernels (`0` `tanh.approx` instructions in `sm_90a` PTX; `0 B` spills across all `32/32` compiled configurations, `83–154` regs).
- **Hardware paths**:
  - `_bwd_tma_full_gl`: SM90 2D TMA `a_desc`/`b_desc` + overlapped 2D TMA `(G, U)` prefetch + `warpgroup_mma` (`m64n64k16` / `m64n128k16` / `m64n256k16`) + chunked SMEM-staged SwiGLU epilogue + 2D TMA bulk store (`RECOMPUTE_ACT={False, True}`).
  - `_wgrad_fp32_tma_gl` / `mm_bf16_cast`: auto-selected per `(M, N, K)` in `select_bwd_impl` (`>= 2%` win margin required over deterministic cuBLAS Stream-K + FP32 cast).

---

## Mode 1: Standalone Part B Port (on `v1_130m` + `G1` / `gd_a2`)
1. Copy `sr40_mlp_bwd_gl.py`.
2. In `model.py`:
   ```python
   import sr40_mlp_bwd_gl
   _A6_MLP = sr40_mlp_bwd_gl  # also auto-discovered by Area A10 (`sr43_sac_ckpt` / `inkling_ckpt`)
   ```
   and inside `_mlp_and_sconv` and `_mlp_normed_and_sconv`:
   ```python
   out = sr40_mlp_bwd_gl.mlp_core_partb(h, wg, wu, wd, gate_cap, up_cap)
   ```
3. In `train.py` (once before `M.compile_blocks()`, rank-0 benchmark + broadcast):
   ```python
   ch_m, ln_m = sr40_mlp_bwd_gl.select_bwd_impl(
       device, [(N_micro, int(args.hidden), int(args.inter))], packed_modes=(False,), iters=20
   )
   # broadcast ch_m to all ranks, then:
   sr40_mlp_bwd_gl.BWD_IMPL.update(ch_m)
   ```

---

## Mode 2: Unified 3-Way Area A6 (`Part A sr39 + Part B sr40 + Part C sr41`)
1. Copy `sr39_mlp_fwd_gl.py`, `sr40_mlp_bwd_gl.py`, and `sr41_mlp_packed.py`.
2. Wire Part A + Part B into Part C at import:
   ```python
   sr39_mlp_fwd_gl.register_into(sr41_mlp_packed)
   sr40_mlp_bwd_gl.register_into(sr41_mlp_packed)
   ```
3. Run `sr40_mlp_bwd_gl.select_bwd_impl(device, [(N_micro, hidden, inter)], packed_modes=(True,), iters=20)` on rank 0 and broadcast `BWD_IMPL` before `M.compile_blocks()`.

---

## Mode 3: `1.2B` Fixed `sac_full` (`A10`) + `A6` (`+0.00 GiB` Zero-Slab / Zero-`act`-Save Bridge)
At `1.2B` (`18L, D=2048, I=5696, N=32,768`), saving `act [N, I]` across 18 uncheckpointed `sac_full` layers would cost `+6.26 GiB`, and a persistent BF16 weight slab would cost `+1.173 GiB`. Part B's `RECOMPUTE_ACT=True` emits `(d_gu [N, 2*I], act [N, I])` in **one** SM90 TMA+wgmma backward pass (`full_64x256_s3_w4`, `0` extra GEMMs, `0` extra `gu`/`d_act` HBM roundtrips):
- **Standalone Part B + `A10` (`M._A6_MLP = sr40_mlp_bwd_gl`)**: `sr43_sac_ckpt` (`sr-42` `a10_wave3_prod` / `sr-43` `a10_phase2_prod`) automatically calls `sr40_mlp_bwd_gl.mlp_core_sac_mm(h, wg, wu, wd, gate_cap, up_cap)`, which saves **only** `(h, wg, wu, wd, gate_b, up_b)` (`+0.000 GiB` persistent slab and `0 B` `act` saved — keeping all `18/18` layers in `sac_full` at `68.83 GiB alloc / 69.24 GiB reserved <= 72 GiB` while fusing `d_act + swiglu_bwd + act`, packing `dh = mm(d_gu, w_gu_dt)`, and packing `dw_gu`).
- **Unified 3-Way A6 (`M._A6_MLP = sr41_mlp_packed`)**: `sr43_sac_ckpt` calls `sr41_mlp_packed.mlp_core_sac_mm(...)`, which routes backward through `sr40_mlp_bwd_gl.fused_dact_swiglu_bwd_and_act` (`0 B` `act` saved).
