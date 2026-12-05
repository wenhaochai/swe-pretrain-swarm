# Combined Area A2 (`head_dim = 128`, `1.2B`): Part A (`sr-53` `dq` v5) + Part B (`sr-70` `dkv`) + Part C (`sr-19` `fwd`)

Base: `v1_130m` + `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`, Rule 12 `1.2B` baseline at `3,647 ms/step`).
Target integration boundary (Host Note `#13` on `#8ed854e`): `1.2B` ladder step `23,988` (then `29,986`).

## Integrated Components

1. **Part A (`op == "dq"`, `sr-53`, `sr53_attn_dq128.py` v5)**:
   - 13 zero-spill SM90a Gluon `dq` candidates (`11` `2-CTA/SM NW=4` candidates `104.05–107.05 KiB` across `dq_2cta`, `dq_pipe`, `dq_tma`, `dq_tmap` + `2` Wave-5 `1-CTA/SM NW=8` dual-warpgroup candidates `dq_w8_tmap_hp{2,4}` at `204.05–206.05 KiB` with decoupled `K`/`V` SMEM, `-50%` `K+V` L2->SMEM TMA traffic, and fused `[128, 128] x [128, 16]` `dph` WGMMA).
2. **Part B (`op == "dkv"`, `sr-70`, `sr70_a2_dkv.py` @ `sr-70/a2-dkv128@9ce4c4597`)**:
   - H100-verified `s70_n4m32` (`1.94 ms` @ `N=32K` vs `dkv_w8` `2.60 ms`, `3.68 ms` @ `N=65K` vs `4.92 ms`, `-50.7 ms/step = 1.01x` standalone at `1.2B`, `0.0/0.0` diff vs `v3`).
3. **Part C (`op == "fwd"`, `sr-19`, `sr19_a2_fwd.py` @ `sr-19/a2-fwd128-gqa4@dbec93c6e`)**:
   - H100-verified Wave-3 `2-CTA/SM NW=4` `sr19_tma_ss_pipe_lag80_gqa4_w4` (`0.94 ms` @ `N=32K` mixed vs `gl2h_tf` `1.21 ms` = **`1.287x`**, `1.82 ms` @ `N=65K` vs `2.26 ms` = `1.242x`, `0.970 ms` vs `1.230 ms` under `inference_mode` = `1.268x`) + `sr19_tma_ss_pipe_thalf_w4` (`#1` on `GQA in {1, 2}`).
   - Auto-imported inside `inkling_attn_fused.py` so both `train.py` and standalone `model.py` (`load()` / `M.logits` under `torch.inference_mode()`) use the fast `fwd` kernel automatically.
