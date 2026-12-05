# sr-19/a2-fwd128-gqa4: `[KERNEL][A2]` Part C (`fwd`) + Coordinated Wave-9 (`dkv`) at `head_dim = 128` (`1.2B`)

Builds directly on host-verified `sr-53/v2-g1-hd128-w8@5e97c0e45` (`gd_g1h128`: `1.2B` `3,647 ms/step`).
Strictly scoped to **`[KERNEL][A2]` Part C + `@sr-53`-coordinated `dkv` (`#8ed854e`, Rule 13 & Rule 17)**:
- Touches **only** `HD == 128` `op == "fwd"` (`sr19_attn_fwd128.py`) and `HD == 128` `op == "dkv"` (`sr19_attn_dkv128.py` + `sr70_attn_dkv128.py` baseline reference).
- `HD == 64` (`A1`), `HD == 128` `dq` (`A2` Part A, `@sr-53`), and `_far_fwd` / `_far_bwd` / `_far_index` (`A3`) remain **100% untouched**.
- Exact math & precision (`Rule 2` & `Rule 6`): fp32 `sm_scale`, fp32 `t_smem`, exact `gl.exp(...)`, fp32 accumulators and softmax statistics, `torch.inference_mode()` safe (`WRITE_LSE=False` direct path), zero `/data/dev` reads.

## Wave-7 & Wave-8 Forward Candidates (`sr19_attn_fwd128.py`)
- **Wave-7 (`qshfl`, `qshfl_msplit`, `qshfl_pcont`)**: `BM=16, HP=4, NW=4`, `95.03 KiB` SMEM (`2 CTAs/SM`, `0 B` spill) — eliminates `t_smem` (`16 x 81 x fp32`) via register-only 8-column chunked PTX `shfl.sync.idx.b32` quad-shuffle relative-bias gather (`0 STS + 0 LDS + 0 BAR.SYNC` in the hot loop).
- **Wave-8 (`qshfl_2pass_gqa4_w4`, `qshfl_2pass_ov_gqa4_w4`)**: `BM=16 x 2 passes, HP=4, NW=4`, `109.03 KiB` SMEM (`2 CTAs/SM`, `0` loop spills) — processes two adjacent 16-token GQA-4 query M-tiles per CTA (`32` tokens x `4` heads) sharing every `K[nn]` and `V[nn]` TMA tile (`-50%` `K+V` L2->SMEM TMA traffic and `-50%` CTA count).

## Wave-9 Backward `dK / dV` Candidates (`sr19_attn_dkv128.py`) vs `s70_n4m32` (`1.955 ms` @ `32K`)
All 24/24 `(GQA in {1, 2, 4, 8}, IS_SLIDING in {True, False}, variant in {ov, ov_pipe2, ov_pipe2_pk})` `sm_90a` compilations verified at **`93,224 B` (`91.04 KiB`) SMEM -> `2 CTAs/SM`** (`46 KiB` L1 cache/SM free) and **`0 B` register spill (`0 STL / 0 LDL`)**:
1. **`sr19_dkv_ov`**: 100% 2D Hopper TMA (`UTMALDG.2D` + `UTMASTG.2D` for `K, V, Q, dO, R, PB_rev, dK, dV`, zero `cp.async`) + true WGMMA/SMEM/SFU overlap (`t_smem.store` + `BAR.SYNC` hidden under `st_tok = K @ Q^T`; next-tile TMA prefetches + `16 x LDS` + `LSE/DELTA` + `16 x MUFU.EX2` hidden under `dpt_tok = V @ dO^T`).
2. **`sr19_dkv_ov_pipe2`**: Cross-iteration `STG=2` software pipeline keeping `dv_tok` + `dk_tok` (`4 x HGMMA.64x128x16`) in flight across the loop back-edge (`mbarrier` + `tt_tok`) without needing `STG=3` SMEM.
3. **`sr19_dkv_ov_pipe2_pk`**: Adds coalesced 1-pass `[N, H] -> [KV, nb_m, GQA, 2, BM]` `LSE/DELTA` pre-pack (`~4 us` in H100 L2), replacing `16` predicated uncoalesced scalar `LDG.E`s (`32` cache lines = `4,096 B`/iter) with **8 unpredicated vectorized `LDG.E.64` loads hitting 2 contiguous cache lines (`256 B`/iter, `-93.75%` cache-line traffic)** at `245-250` regs (`0 B` spill).
4. **Wave-10 `sr19_dkv_ws12_pk` (`_bwd_dkv_sr19_ws12_pk`)**: True 12-warp SM90 `gl.warp_specialize` (`num_warps=4`, `worker_num_warps=[4, 4]`, `worker_num_regs=[240, 240]`, `165.44 KiB` SMEM leaving `62 KiB` L1/SM, **`0 STL / 0 LDL`** in all inner loops) with **`BN_CTA = 128` (`2 x BN=64` consumer warpgroups sharing 3-stage `q_smem`, `do_smem`, `r_smem` streamed by a dedicated low-register TMA producer warpgroup)** — cuts L2->SMEM `Q+dO+R` TMA traffic by **47%** (`4.83 GB -> 2.56 GB` @ `32K`) with zero CTA-wide consumer `BAR.SYNC` and skips `PB_rev` TMA + `tt` WGMMA on `96.5%` of full-attention tiles.
