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
2. In `model.py`, inside `_mlp_and_sconv` and `_mlp_normed_and_sconv`:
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

## Mode 3: `1.2B` Fixed `sac_full` (`A10`) + `A6` (`-6.26 GiB` Zero-`act`-Save Bridge)
At `1.2B` (`18L, D=2048, I=5696, N=32,768`), saving `act [N, I]` across 18 uncheckpointed `sac_full` layers costs **`6.26 GiB`** (`69.24 GiB` `reserved_gb` standalone). Part B's `RECOMPUTE_ACT=True` emits `(d_gu [N, 2*I], act [N, I])` in **one** SM90 TMA+wgmma backward pass (`0` extra GEMMs, `0` extra `gu` HBM reads), dropping `sac_full + A6` peak reserved memory by **`-6.26 GiB`** (`~64.1 GiB <= 72 GiB`):
- **With Unified 3-Way A6 (`sr41_mlp_packed`)**: call `sr41_mlp_packed.mlp_core_sac_mm(h, wg, wu, wd, gate_cap, up_cap)` inside `sac_full`'s MLP block (automatically invokes `sr40_mlp_bwd_gl.fused_dact_swiglu_bwd_and_act`).
- **With Standalone Part B (`sr40_mlp_bwd_gl`)**: call `sr40_mlp_bwd_gl.set_saves_act(False)` once at startup on `1.2B` (`mlp_core_partb` routes to `sr40::mlp_down_partb_noact`, saving `(gate_b, up_b)` only and computing `(d_gu, act)` in one pass).
