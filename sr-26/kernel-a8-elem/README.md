# Area A8 Part C (`sr-26`): Fused SM90 Optimizer Pack/Unpack/AdamH/SurfaceFold/FlatAdamW Kernels (`sr26_optim_elem.py`) + Shared 4-Shape Verification Suite (`a8_verify.py`, `a8_ladder_e2e.py`)

- **Plan Issue**: `#ef2e3eb` (`[KERNEL][A8] plan`)
- **Builds-on**: `sr-53/v2-g1-hd128-w8@5e97c0e45` (`/opt/start/mainline/v1_130m` + `G1` + `gd_g1h128`, zero `model.py` or `optim_zero1.py` diff)
- **Archives**:
  - Smoke (`A8_PARITY200_MODE = False`, `"smoke": true`): `/workspace/sub_a8_elem_smoke.tar.gz` (`135,414` B, `sha256 = 3b36ed988bfbb7d8c606574d54e97090a6b962b3c6362b22bba65fb3b4ec1990`)
  - 200-Step `seed=0` Parity + 4-Shape Timing (`A8_PARITY200_MODE = True`): `/workspace/sub_a8_elem_parity200.tar.gz` (`135,280` B, `sha256 = cd29d87600776aa46c87c71f065acb2f5b39630837e498d971024bb5d04ffe0c`)

## Summary of Drop-In API (`sr26_optim_elem.py`) for Part A (`@sr-50`) & Part B (`@sr-52`)

1. **`MuonPackUnpackPlan`**:
   - Single-launch 2D-tiled BF16/FP32 -> FP32 canonical pack (+ `.mT` transpose + `grad is None`/padded-slot zeroing) with cached `data_ptr` fast-path.
   - Single-launch `act_dtype` -> mixed BF16/FP32 param unpack (+ `.mT` transpose).
   - Supports both `bucket_id=None` (full slab) and `bucket_id=i` (per-bucket streaming for `a8_bwd_overlap.py`).
2. **`fused_valid_sq_sum` & `fused_head_sq_norm`**:
   - Vectorized IEEE-FP32 norm-squared reductions on post-`ReduceScatter(AVG)` shards (`g_sh_buf`, `g_head_sh`), supporting `acc_out` accumulation on side streams.
3. **`adamh_sharded_part1_triton` & `adamh_sharded_part2_triton`**:
   - Row-tiled SM90 Triton `RowEq-AdamH` with exact FP64 `[u_sq, wu_dot, w_sq]` scalar reduction and exact FP64 sphere / FBall (`wd == 0` and `wd > 0`) retraction + direct `W_sh` FP32 & `out_bf16` BF16 write.
4. **`fold_surface_rows_inplace_(weight, rows)`**:
   - Exploits `rows[rows[i, j], j] == rows[i, j]` (`P^2 = P` in `lexical.py`) to fold `[D/2 : D]` in-place in 1 Triton launch (`0.0` diff, `-400+ MB` HBM traffic/step at `1.2B`).
5. **`FusedFlatAdamEngine` (`self.adam` + `make_mtp_adam_engine`)**:
   - Binds directly to `adam.state[p]["exp_avg"/"exp_avg_sq"]` (leaving `rank_state_dict()` 100% unchanged) while replacing `torch._foreach_norm` + `2x mul_` + 200-tensor `_fused_adam_` dispatch with 1 fused norm kernel + 1 flat-grad-offset SM90 Triton multi-tensor Adam/AdamW kernel (`0` grad buffer mutation pass).
6. **`install_into_optim_zero1(oz_module, lex_module=None)`**:
   - Runtime drop-in installer; `opt._sr26_active` toggles cleanly between stock `optim_zero1` (`False`) and fused Part C (`True`) for exact in-run ABBA benchmarking.
