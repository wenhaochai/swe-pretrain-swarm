# sr-19/a2-fwd128-gqa4: `[KERNEL][A2]` Part C — Zero-Spill SM90 Hopper Gluon Forward Matrix for `head_dim = 128` (`1.2B`)

Builds directly on host-verified `sr-53/v2-g1-hd128-w8@5e97c0e45` (`gd_g1h128`: `1.2B` `3,647 ms/step`, `_band_fwd_gl2h_tf = 1.18 ms` @ `N=32,768`, `2.27 ms` @ `N=65,536`).
Strictly scoped to **`[KERNEL][A2]` Part C (`#8ed854e`, Rule 13)**:
- Touches **only** `HD == 128` forward (`op == "fwd"` in `sr19_attn_fwd128.py` + thin registration in `inkling_attn_fused.py` + `hd128_verify.py`).
- `HD == 64` (`A1`), `HD == 128` `dq` (`A2` Part A) / `dkv` (`A2` Part B), and `_far_fwd` / `_far_bwd` / `_far_index` (`A3`) remain **100% untouched**.
- Exact math & precision (`Rule 2`): fp32 `t_smem` (`[BM*HP, LAGW + 1]`), fp32 `qk`/`pv` accumulators and softmax statistics, `torch.inference_mode()` safe (`_attn_fwd` direct path).

## 2x3 SM90a Zero-Spill Forward Design Matrix (`sr19_attn_fwd128.py`)

Verified via `triton.compile` + `ptxas -v -arch=sm_90a` across both `IS_SLIDING=True` and `IS_SLIDING=False` (`12` compilations, **0 B spill, 0 warnings**):

1. **`_fwd_sr19_tf_fast` (`BM=64, HP=1, NW=4, cp.async`)**:
   - `105.00 KiB` SMEM (`2 CTAs/SM = 8 warps/SM`), `226 / 234` regs, `0 B` spill.
   - Adds GQA L2 block swizzling (`_swizzle_gqa`, grouping all 4 query heads sharing a KV head across co-scheduled SMs), `ALL_BAND` fast path (`tl.fma(qk, sm_scale, bias)` skipping interior `dist < REL` predicates), non-blocking `warp_specialize_mma` overlapping next-tile `t = r @ P^T` / skewed `t_smem` gather / `m_ij`/`l_ij` rescale with asynchronous `wgmma`, and 2x `fdiv` epilogue (`inv_l` + `tl.math.log2(l_i) * LN2`).
2. **`_fwd_sr19_tma_fast` (`BM=64, HP=1, NW=4, Hopper 2D TMA`)**:
   - `105.02 KiB` SMEM (`2 CTAs/SM = 8 warps/SM`), `217 / 224` regs, `0 B` spill.
   - Replaces per-thread `cp.async` address generation for `K`, `V`, and reversed `P` (`PB_rev`) with Hopper TMA hardware (`TensorDescriptor` `.param .align 64 .b8 [128]` + `mbarrier` + `elect.sync` single-thread issue, zero global workspace allocations).
3. **`_fwd_sr19_gqa4_packed` (`BM=16, HP=4, NW=4, cp.async`)**:
   - `105.00 KiB` SMEM (`2 CTAs/SM = 8 warps/SM`), `237 / 239` regs, `0 B` spill.
   - Packs all `HP=4` GQA query heads of 16 tokens (`64` rows total = exact `wgmma` M=64 atom in 1 warpgroup) per CTA, giving `4x` finer query-block document-boundary pruning (`kv_lo` at `BM=16` vs `BM=64`), `-4.4%` sliding boundary tiles (`ceil((1023+16)/64)=17` vs `18`), and `LAGW=128` (`BM+BN-1 = 79 <= 128`).
4. **`_fwd_sr19_tma_gqa4_packed` (`BM=16, HP=4, NW=4, Hopper 2D TMA`)**:
   - `105.02 KiB` SMEM (`2 CTAs/SM = 8 warps/SM`), `217 / 225` regs, `0 B` spill.
5. **`_fwd_sr19_gqa4_packed` (`BM=32, HP=4, NW=8, cp.async`)**:
   - `138.00 KiB` SMEM (`1 CTA/SM = 8 warps/SM`), `229 / 231` regs, `0 B` spill.
   - Packs `32` tokens x `4` GQA heads = `128` query rows across 2 warpgroups (`warps_per_cta=[4, 1]`) sharing a single `K/V/PB` double buffer in SMEM -> **`-51.5%` global->SMEM `K/V/PB` tile fetches across the entire H100** (`1,024 * 17.5` vs `2,048 * 18` at `N=32,768`) + `2x` finer `kv_lo` doc-boundary pruning.
6. **`_fwd_sr19_tma_gqa4_packed` (`BM=32, HP=4, NW=8, Hopper 2D TMA`)**:
   - `138.02 KiB` SMEM (`1 CTA/SM = 8 warps/SM`), `217 / 225` regs, `0 B` spill (`-51.5%` `K/V/PB` tile fetches + `0` LSU `cp.async` instructions via Hopper 2D TMA).
