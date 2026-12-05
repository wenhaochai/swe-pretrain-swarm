# `[KERNEL][A2]` Part C (`hd=128` Forward `_band_fwd` at `1.2B`) — 200-Step Parity, Timing & Segment-Resume Suite (`sr-19`)

## Parent Baseline
- **Base commit**: `origin/sr-53/v2-g1-hd128-w8@5e97c0e45` (`gd_g1h128`: `1.2B` `3,647 ms/step` steady-state, `_band_fwd_gl2h_tf = 1.18 ms` @ `N=32K`, `2.27 ms` @ `N=65K`; `_dq_gl2h = 2.77 ms`; `_dkv_w8 = 2.59 ms`).
- **Area boundaries (`Rule 13`, `#8ed854e`)**: Only `HD == 128` `op == "fwd"` (`sr19_attn_fwd128.py` + `op == "fwd"` candidates in `inkling_attn_fused.py`) is modified. `HD == 64`, `HD == 128` `dq`/`dkv`, and `_far_*` are untouched.

## In-Job 200-Step `1.2B` Parity & Timing Protocol (`a2_parity200.py` + `train.py`)
Runs BOTH arms on the **same 8xH100 node** at the exact `1.2B` (`1_2b`, `w7880`) ladder geometry:
- `(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=2*sqrt(128); batch=32, micro=1, act_ckpt=1, sched_steps=59971)`
1. **`gd_g1h128` (`GL128_SR19 = False`)**: 200 steps from `seed = 0`, logging per-step `dt_ms` (**max over ranks**), `loss`, `grad_norm`, and `peak_mem_gb`.
2. **Segment-boundary switch & resume (`step 20 -> step 21`)**: Restores `rank_state_dict` + `shared_sd` + `model` + `mtp` + RNG at step 20, switches `_GL_STATE` to `sr19_a2_fwd128`, runs step 21, and verifies `state_dict` / `rank_state_dict` key identity, step-21 `|dLoss|`, and folded FP32 parameter relative L2 checksum.
3. **`sr19_a2_fwd128` (`GL128_SR19 = True`, locking `dq` & `dkv` to `gd_g1h128`)**: 200 clocked steps from `seed = 0`, reporting steady-state (`steps 21..200`) median/mean/p10/p90 `ms/step` (**max over ranks**), `speedup_x`, `dLoss_step1`, `dLoss_max_200`, `dLoss_step200`, `grad_norm`, and `peak_mem_gb`.
