# `a6_3way_prod`: Area A6 (`#2562dc0`) Zero-Diff-`model.py` 3-Way Production Package (`v3.3`)

Exact-math SM90 Hopper MLP acceleration across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`), with **0 bytes diff** against `/opt/start/mainline/v1_130m/{model.py,data_prep.py,optim_zero1.py,lexical.py,inkling_sconv.py,inkling_static_sconv.py,inkling_ckpt.py,inkling_attnres_v2.py}` and **0 `tanh.approx`** instructions anywhere (`libdevice.tanh` IEEE-754 exact across all `sm_90a` PTX kernels, `0 B` register spills).

## Self-Contained Kernel Modules (Disjoint 3-Way Split)
- **`sr39_mlp_fwd_gl.py` (`@sr-39`, `v5c @ 5fe81a10b`)**: SM90 Hopper Gluon `@gluon.jit` zero-repack Dual-TMA-slice `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) / `wgmma.m64n256k16` (`154` regs) + `2x NUM_SMS = 264` persistent `gl_pers2x_128x64_s3_w8` + CUDA Graph capture guard (`A11`).
- **`sr40_mlp_bwd_gl.py` (`@sr-40`, `v4.1 @ 63af31f47`)**: SM90 Hopper Gluon `@gluon.jit` full-TMA `wgmma` + pre-`kt=0` 2D TMA `(G, U)` prefetch + `stmatrix` + 2D TMA `(dg, du, act)` bulk store (`83–94` regs `2 CTAs/SM` & `154` regs `m64n256k16`, `0` `tanh.approx`, `0 B` spill) + deterministic `Split-K=1` SM90 `wgmma` direct-FP32 `wgrad` (`0` `atomicAdd`).
- **`sr41_mlp_packed.py` (`@sr-41`, `v3.3`)**: Step-cached `[2*I, D]` packed BF16 MLP slab (`_foreach_copy_` + `_ws_dirty` & `_version` invalidation) + `_in_outer_ckpt_fwd()` outer-checkpoint `gu` write-skip + single-pass `48`-reg `128-bit` `v4.b32` `softcap_swiglu_bwd_and_act` + `mlp_core_sac_mm` / `SAVES_ACT` / `set_saves_act()` zero-extra-HBM (`840 MiB/layer`) `A10` SAC bridge + `patch(M)` / `autotune_and_broadcast(...)`.

## 2-Line Host Integration (Zero `model.py` Edits)
1. Copy `{sr39_mlp_fwd_gl.py, sr40_mlp_bwd_gl.py, sr41_mlp_packed.py}` alongside stock `model.py` (`0` diff lines, `0` import-time env-var mutations; standalone `score.py` `importlib` load leaves `model.py` completely untouched).
2. In `train.py` (alongside `inkling_sconv.patch(M)` / `inkling_static_sconv.patch(M)` / `inkling_ckpt.patch(M)`):
```python
import sr41_mlp_packed

sr41_mlp_packed.patch(M)
# Once CUDA + dist are initialized (collective-safe rank-0 autotune + broadcast):
sr41_mlp_packed.autotune_and_broadcast(
    M, device, [(N_micro, int(args.hidden), int(args.inter))], rank=rank, world=world
)
```
- Disable/toggle dynamically (e.g. for live segment-boundary ABBA checks) via `M.set_a6_mlp_enabled(False)` / `M.set_a6_mlp_enabled(True)` or `M.compile_blocks(also_stock=True)`.
- Automatically integrates with Area `A10` (`sr43_sac_ckpt` discovers `M._A6_MLP.mlp_core_sac_mm`) and Area `A9` (`sr27_comm_ag` wraps `M._A6_MLP.refresh_model_mlp_cache` + `M.set_a6_mode`).
