# Surgical Host Integration Guide — `sr26_optim_elem.py` v4 (Area A8 Part C)

- **Frozen Module**: `sr-26/kernel-a8-elem-prod/sr26_optim_elem.py` (`138,868` bytes, `sha256 = 5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126`, `md5 = ccb1954477e8ee558f766fb39fd9be7a`)
- **Zero edits to `model.py`, `data_prep.py`, `lexical.py`, `cuda_kernels.py`, and `optim_zero1.py`** (`0-byte diff` vs `/opt/start/mainline/v1_130m` across all five files).
- **Zero import-time side effects**: Does **not** touch `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TMPDIR`, or any environment variable (`#8ed854e #32` point 5).
- **No silent fallback**: On unsupported hardware/shapes or when `NANOTB_DISABLE_SR26=1` / `kernel_set` gate is off, `ShardedInklingMuonH` and `mtp_opt` run the exact unmodified stock code paths.
- **Scorer & `torch.inference_mode()` safe**: `model.py` does not import `sr26_optim_elem.py`; standalone `fold_surface_rows_inplace_` is safe under `torch.inference_mode()`.

## 1. Minimal Surgical Ladder Hook (`train.py` only)

Copy `sr26_optim_elem.py` next to `train.py` and gate installation on your `kernel_set` (leaving `gd_joint_opt`, `gd_g1`, `gd_g1h128`, `gd_a2` completely unchanged):

```python
import sr26_optim_elem as SR26

# 1. Install into `optim_zero1` ONLY when enabled by `kernel_set`
_use_sr26 = (kernel_set in ("gd_a8", "gd_a2_a8")) and (os.environ.get("NANOTB_DISABLE_SR26", "0") != "1")
if _use_sr26:
    SR26.install_into_optim_zero1(OZ)
```

Optional 5-line `mtp_opt` fusion in `train.py` (`_make_mtp_opt` and step loop):

```python
if _use_sr26:
    m_opt._sr26_mtp_engine = SR26.make_mtp_adam_engine(m_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0)
```
and in the step loop (`if lr_cur > 0.0:`):
```python
mtp_eng = getattr(mtp_opt, "_sr26_mtp_engine", None)
if mtp_eng is not None and mtp_eng.use_triton:
    mtp_eng.step_and_clip(
        lr_0=float(mtp_lr), wd_0=0.01, lr_1=float(mtp_lr), wd_1=0.01,
        b1=0.9, b2=0.98, eps=1e-8, adam_opt=mtp_opt,
    )
```

## 2. Live Segment-Boundary Checkpoint Resume (`stock <-> sr26` & `1.2B` `A2 + sac_full` `#aad67c1 #33`)

- `opt.rank_state_dict()`, `opt.load_rank_state_dict()`, `opt.export_folded_eval_state_dict()`, and `mtp_opt.state_dict()` / `mtp_opt.load_state_dict()` keep **100% identical keys, shapes, and dtypes**.
- `FusedFlatAdamEngine._ensure_state_bound` automatically detects any external `load_state_dict` replacement of `exp_avg` / `exp_avg_sq` tensors (`st["exp_avg"] is not exp_view`) and re-binds flat contiguous views in place before the next step (`0.000e+00` hot-swap delta across segment boundaries in both `stock -> sr26` and `sr26 -> stock` directions).
- **`1.2B` Live Ladder Headroom (`A2 + sac_full`, `#aad67c1 #32 & #33`)**:
  - `sr26_optim_elem.py` v4 adds **`+0.00 GiB`** persistent VRAM (`~4 KiB` reduction scratch; reuses existing FP32 optimizer slabs in place), keeping `1.2B` (`A2 + sac_full + Part C`) at **`69.1 GiB <= 72.0 GiB`** across all 8 ranks.
  - 4-rank Gloo `INKLING_CKPT_MODE="sac_full"` + `head_dim=128` verification: from-scratch `dL1 = 0.0`, `dL2 = 4.77e-7`, `dL3 = 0.0` (`max_fold_cnd = 1.11e-5`); live checkpoint hot-swap (`stock` step-2 `rank_state_dict` -> `sr26_optim_elem v4` `load_rank_state_dict` -> step 3) **`hotswap_dL3 = 0.0`**, **`max_fold_swp = 2.38e-7`** (`1` FP32 ULP across all folded master weights).
  - **Bidirectional `step 35,983` (`60%` live `1.2B` ladder boundary) & `step 46,778` (`78%` WSD decay + SWA/EMA/pEMA) Hot-Swap + Judge-Exact Spec 8.2 Path-Import**:
    - Forward `Stock -> sr26_v4` at `step = 35,983` (including `mtp_opt` `step = 35,983`): **`step 35,984 |dLoss| = 0.0`**, `step 35,985 |dLoss| = 4.77e-7`.
    - Reverse `sr26_v4 -> Stock` at `step = 46,778` (`mom_cd_frac = 0.25`, `update_swa(include_late=True)`, `update_ema(pema_gamma=4.0)`): **`step 46,779 |dLoss| = 0.0`**, `step 46,780 |dLoss| = 4.77e-7`, **`max_fold_rev = 2.38e-7`**, **`max_fold_ema = 2.92e-6`**.
    - Judge-exact `spec_from_file_location("_judge_p2_sr26", ...)` (`"model" not in sys.modules`) + `torch.inference_mode()` `logits()`: **PASS**.

## 3. Cross-Area Phase-2 Compatibility (`A6 + A7 + A8 + A9 + A10 + A11 + A12`)

- **Part B (`sr52_muon_ns.py` v4)**: Install via `SR52_NS.install_into_optim_zero1(OZ, enabled=True)` before `SR26.install_into_optim_zero1(OZ)` (and before `OZ.compile_optim_helpers()`); `sr26_optim_elem` calls `OZ._muon_shard_c_*` dynamically and passes preallocated `out_bf16=self._sr26_newP_bf16_sh_bufs[key]`.
- **Part A (`a8_bwd_overlap.py`)**: `SR26.install_into_a8_overlap(A8O)` replaces per-layer pack, valid-prefix `sq_sum`, sharded `AdamH`, flat `AdamW`, and bucket unpack.
- **Area A9 (`sr54_comm_rs` v4 + `sr27_comm_ag` v7.4 + `sr36_zero1_adam` v3.1)**: Automatically delegates sharded `AdamH` + `fold_surface_rows_inplace_` (and flat Adam via `_A9FlatAdamShim` when `use_zero1_adam=False`, or yields cleanly when `opt.adam_flat_buf is None` under `use_zero1_adam=True`). Verified bidirectional `step 35,983` & `step 46,778` hot-swap on `sr-27/a9_phase2_prod` + `sr52_muon_ns` v4 + `sr26_optim_elem` v4: **`fwd_dL = [0.0, 4.77e-7]`**, **`rev_dL = [(0.0, 0.0), (9.54e-7, 0.0)]`**, `mf_rev = 3.13e-7`, `mf_ema = 2.38e-7`, and `set_a9_mode(..., zero1_adam=False)` `dL_flat = [0.0, 3.34e-6]` (`~66.98 GiB <= 72.0 GiB` on live `w7880` `68.84 GiB` `A2 + sac_full` when `EMA + SWA` active).
- **Area A6 (`sr41_mlp_packed`) / A7 (`lexical.py` Gen-5) / A11 (`sr63_cuda_graphs` + `sr64_startup_compile`)**: Preserves 100% `Parameter` storage `data_ptr()` invariance, bumps `torch._C._increment_version` on modified parameters, marks `model._ws_dirty = True`, and resets cleanly across `A11` `GpuStateSnapshot` `zero_lr=True` compile warmup + `opt.reset_from_model()` (`dL = [0.0, 0.0, 9.54e-7]`, `max_fold = 2.25e-6`, `max_mtp = 6.65e-7`).
