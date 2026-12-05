# Surgical Host Integration Guide — Unified Area A8 (`Part A + Part B_v4 + Part C_v4`)

- **Self-Contained Modules (`sr-26/kernel-a8-abc-v3-prod/`)**:
  1. `sr26_optim_elem.py` (`Part C v4`, `@sr-26`, `138,868`B, `md5 = ccb1954477e8ee558f766fb39fd9be7a`) — SM90 multi-matrix `64x64` pack/unpack, valid-prefix `sq_sum`, 1-row/CTA FP64 `RowEq-AdamH`, `fold_surface_rows_inplace_`, and `IS_VEC: tl.constexpr` flat-slab FP32 `Adam`/`AdamW`.
  2. `sr52_muon_ns.py` (`Part B v4`, `@sr-52`, `2-CTA/SM` `split2` `PolarExpress` + fused NorMuonH tail, `0B` spill).
  3. `a8_bwd_overlap.py` (`Part A`, `@sr-50`, reverse-layer backward `ReduceScatter` + `head_stream` / `adam_stream` / `ag_stream` overlap).
- **Zero edits to `model.py`**, **zero import-time env-var mutations** (`#8ed854e #32` point 5), **`torch.inference_mode()` safe**, and **100% checkpoint-schema & segment-boundary hot-swap compatible** (`stock <-> A8`).

## Minimal Ladder Wiring (Gated on `kernel_set`)

- **Part B + Part C only (zero changes to `optim_zero1.py` or backward hooks; works identically with or without Area A9)**:
  ```python
  import sr52_muon_ns as SR52
  import sr26_optim_elem as SR26

  if kernel_set in ("gd_a8_bc", "gd_a8"):
      SR26.install_into_optim_zero1(OZ)
      SR52.install_sr52_muon_ns(OZ)   # call after OZ.compile_optim_helpers()
  ```
- **Full Unified `Part A + Part B_v4 + Part C_v4` (adds reverse-layer backward RS overlap)**:
  ```python
  import a8_bwd_overlap as A8O
  import sr52_muon_ns as SR52
  import sr26_optim_elem as SR26

  if kernel_set == "gd_a8_abc":
      SR26.install_into_optim_zero1(OZ)
      SR26.install_into_a8_overlap(A8O, OZ)
      SR52.install_sr52_muon_ns(OZ)   # call after OZ.compile_optim_helpers()
  ```
  and before the final microbatch backward (`if is_last:`):
  ```python
  opt.begin_backward_overlap(
      lr=lr_cur, adam_lr=adam_lr_cur, mom_cd_frac=cd_frac,
      batch_mult=1.0, fball_radius_scale=1.0,
      mtp_opt=mtp_opt, mtp_flat_buf=mtp_flat_buf, mtp_lr=mtp_lr_cur,
  )
  ```
  (with `SR26.set_a8_abc_mode(opt, OZ, SR52, mtp_opt, enabled=False)` restoring 100% unmodified stock behavior at any step).
