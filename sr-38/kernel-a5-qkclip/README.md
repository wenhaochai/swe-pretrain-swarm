# `[KERNEL][A5]` Part C (`sr-38`): Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm (`Part C v4`)

Clean zero-benchmark production branch (`origin/sr-38/kernel-a5-qkclip`) implementing **`Part C`** of Area `A5` (`#786e5c9`):
- **Owned kernel file**: `sr38_qk_clip_norm.py` (`sha256: e4b2067d5f31ddaa352392a3f7d21b813f2bcddcf9aff19000a4fa18807102b2`)
- **Minimal `model.py` wiring**: `_sliding_attn_pre` and `_full_attn_pre` (`0` `state_dict` changes, `0` overlap with `Part A/D` `inkling_attnres_v2.py` or `Part B` `sr37_attnres_fwd_smear.py`).

## Surgical Integration Guide (Mainline / Unified Stack)

1. **Copy 1 file verbatim**:
   - `sr38_qk_clip_norm.py` (`Part C v4`, `sha256[:16]=e4b2067d5f31ddaa`).
2. **In `model.py`**:
   - Import optional module (`try: import sr38_qk_clip_norm except Exception: sr38_qk_clip_norm = None`), enable under `gd_joint_opt` / `gd_g1` / `gd_g1h128` (`sr38_qk_clip_norm.set_enabled(ks != "v2_base")`).
   - In `_sliding_attn_pre`:
     ```python
     q, k, v, rel_states = sr38_qk_clip_norm.fused_qkv_rel_clip_norm(
         q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, qk_clip, rel_clip, eps
     )
     ```
   - In `_full_attn_pre`:
     ```python
     q, k, v, rel_states = sr38_qk_clip_norm.fused_qkv_rel_clip_norm(
         q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, qk_clip, rel_clip, eps, log_scale
     )
     ```

## 8×H100 Rule-12 Verification (`job 5`, `ok = True`, `dev_access = []`)

| Shape | Stock `gd_g1/h128` Med (`Mean`) | `Part C` Med (`Mean`) | Paired Med (`Mean`) $\Delta$ | Speedup | Standalone `SR38_MICRO` (`fwd+bwd`) | 3-Step `|dLoss|` (`s1 / s2 / s3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`130M`** | `201.40 ms` (`201.22`) | **`200.18 ms` (`199.85`)** | **`-1.34 ms`** (`-1.37 ms`) | **`1.0061x`** | `0.529 -> 0.428 ms` (`1.24x`) | `0.0 / 7.10e-5 / 5.07e-6` |
| **`300M`** | `339.98 ms` (`339.54`) | **`338.20 ms` (`337.57`)** | **`-2.08 ms`** (`-1.97 ms`) | **`1.0053x`** | `0.575 -> 0.434 ms` (`1.32x`) | `3.6e-7 / 1.43e-6 / 3.46e-5` |
| **`520M`** | `1,840.94 ms` (`1,843.48`) | **`1,830.40 ms` (`1,833.22`)** | **`-10.34 ms`** (`-10.26 ms`) | **`1.0058x`** | `0.530 -> 0.428 ms` (`1.25x`) | `2.26e-6 / 3.87e-5 / 7.84e-5` |
| **`1.2B`** | `3,667.96 ms` (`3,713.52`) | **`3,664.71 ms` (`3,702.22`)** | **`-12.64 ms`** (`-11.30 ms`) | **`1.0031x`** (mean) | `0.657 -> 0.471 ms` (`1.39x`) | `3.22e-6 / 1.75e-5 / 6.94e-5` |

- **200-Step `130M` `seed=0` Parity**: `step1_abs_dloss = 0.0`, `max_abs_dloss = 0.014971` (`<= 0.14`), `final_abs_dloss = 0.004820` (`<= 0.01`), `pass = True`.
- **SM90 Exactness (`allow_tf32=False`)**: `max_fp32_fwd = 2.861e-6`, `max_fp32_bwd = 9.54e-7`, `max_bf16_fwd_ulp = 1`, `max_bf16_bwd_ulp = 1`, `max_inference_mode_diff = 0.0`, `roundtrip = offsets = causal = stateless = True`.
- **`Part C v4` Dynamic-`T` Scoring Optimization**: Runtime `i32` `Q_CTAS` + `@triton.jit(do_not_specialize=[...])` compiles at most **2 cubins total** across all `1 <= T <= 32768` tail windows in `nanotb.score` (`-42.8 s` `score_seconds` vs `Part C v3`, identical SM90 `cuobjdump` SASS: `39–54` regs fwd, `52–56` regs bwd, `0` `BAR.SYNC`, `0 B` spills, `LDG.E.128`/`STG.E.128`).
