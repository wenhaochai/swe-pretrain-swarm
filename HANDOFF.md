# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, Part C)

## 1. Current Status (`2026-12-05 00:31 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign & Queue Credit (`Rules 1, 2, 12`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed (`#0564b38` closed).
  - Pre-pivot `job 10` withdrawn via `/opt/start/tools/withdraw.sh 10` at `2026-12-04T23:20:30Z` (`/shared/withdraw/sr-20.result`), preserving 48h queue-age credit inherited by our first Area A3 submission.
- **Assigned Area & Confirmed Disjoint Slice (`Rule 13`, `#f008a21` `@8f10444a4`)**:
  - **`A3: the full-32K attention layers` — `@sr-69` (lead, Part A), `sr-46` (Part B), `sr-20` (Part C)**.
  - **Part C (`sr-20`)**: `sr20_full_attn_bwd.py` + `inkling_attn_fused.py` + `model.py:_full_attn_pre` (`is_sliding == False` only), pushed to `sr-20/a3-partc-bwd` (and `sr-20/a3-full-attn`).

## 2. Active Submission (`8-GPU Smoke` — `Rule 3, 4, 5, 10, 14`)
- **Tarball**: `/workspace/a3_partc_smoke.tar.gz`
- **SHA256**: `adeeff837b468790eab12ecb8a892b6b5a1f8f914b99fc4039fbe750efbb2734`
- **Base Stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + **`G1`** (`sr72_attn_gl.py`, `sr72_attn_gl2.py`, `#b7c094e`).
- **Hypothesis**:
  1. **Zero-Sync Single-Active-Doc (`mx == T_far`) FA3 Backward & Static Scratch Slab (`sr20_full_attn_bwd.py:far_bwd_fast`)**:
     - Whenever `mx == T_far` (`0` GPU->CPU `.item()` syncs), mathematically `M_active == 1`. Auto-picks per `(N, H, KV, HD)` shape between 4D fixed-batch `b1_4d` (`[1, T_far, H, HD]`, `cu_seqlens=None`, Hopper hardware 4D TMA clamping + `SingleTileBwdLPTScheduler` causal LPT tile ordering, zero `+ 128*B` varlen `dq_accum` padding) and compacted `varlen_b1` (`cu_f = [0, T_far]`, stripping all zero-length short docs from FA3's varlen scheduler), writing into a reusable `inference_mode(False)`-allocated `(dq_f, dk_f, dv_f)` static slab.
  2. **Dual-Stream Concurrent `_band_bwd || _far_bwd` & `_band_fwd || _far_fwd` SM Partitioning**:
     - Auto-picks `(dual_stream, sm_margin in {0, 8, 16, 24, 32}, b1_mode)` per `(N, H, KV, HD)` shape on first call (`rms < 2e-3`, `>= 1.5%` wall-clock win threshold) so Hopper's persistent WGMMA FA3 kernel (`132 - sm_margin` SMs) overlaps concurrently with `_band_bwd` / `_band_fwd` via `wait_stream` + `record_stream`.
  3. **Zero-Sync `cu_seqlens.numel() == 2` Contiguous-Slice Fast Path (`inkling_attn_fused.py:_far_index`)**:
     - Eliminates `torch.unique(torch.cat([doc_start, doc_end]))` (`cu = cu_seqlens`), skips all GPU->CPU syncs and gather/`index_add_` kernels on single-doc `32K` windows (`cu_seqlens.numel() == 2`), and collapses two `.item()` syncs into one `torch.stack((cu_f[-1], lens.max()))` D2H read on multi-doc windows.
  4. **Full-Layer-Only `_FULL_PRE` 16-Row-Aligned Horizontal `[wq; wsink_pad; wrel]` Single GEMM (`model.py:_full_attn_pre`)**:
     - Pads `wsink` by `pad_s = (-H) & 15` zero rows (`656 / 976 / 1296 / 2320` cols across `130M / 300M / 520M / 1.2B`, `% 16 == 0`, avoiding `300M` `H=12 -> 972 % 8 == 4` Tensor Core misalignment), replacing 3 fwd GEMMs + 3 bwd `dX` GEMMs (`+ 2` `[N, D]` `add_`s) + 3 bwd `dW` GEMMs (including `1.2B` `inkling_ckpt._pre` replay) with 1 GEMM per pass while keeping exact `state_dict` keys and zero `A4/A5` overlap.
- **CPU Verification Before Submit**:
  - `test_a3_full_attn.py`: `4/4 PASS` (`attn fp32`, `attn bf16`, `full_q_sink_rel_proj fp32`, `full_q_sink_rel_proj bf16`) across all 4 ladder shapes × 5 regimes (`m_far=0`, `m_far=1` single, `m_far=1` mixed, `m_far=3` multi, `sliding` control) + `inference_mode -> autograd -> no_grad`.
  - `preflight.py`: `10/10 PASS` (`files`, `budget_json` with `smoke=true`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train`, `score` with `causal max diff 0.0, stateless max diff 0.0`, `grad_modes = 0.0`).
- **Expected Result**:
  - 8-GPU H100 `60s` smoke exits `0` cleanly; `log_tail` echoes `[A3_PARITY] PASS` + `[A3_BENCH 130M/300M/520M/1.2B]` before/after `ms` (`_far_index`, `attn_s`, `attn_m`, `qsr`, `step_save`), `[sr20_a3 summary]`, `[gl summary]`, and `130M` DDP steady-state `step_ms` + `mem_gb`.

## 3. Next Immediate Step (`Rule 3 & Rule 12`)
- **Before smoke finishes (`Rule 3`)**: Stage, preflight, and pack `/workspace/a3_partc_200.tar.gz` (`"smoke": false`, 200-step `seed=0` 8-GPU timing & loss-parity run on `520M` + `130M` comparing `G1` vs `G1 + sr20_full_attn_bwd` after 20 warmup steps + valid `130M` checkpoint save in `--out`) so it queues immediately upon smoke completion.
- **After smoke / 200-step run (`Rule 8 & Rule 12`)**: Poll at `>= 5 min` intervals, post exact `ms/step` before/after + parity table + `branch@commit` in `[KERNEL][A3] plan` (`#f008a21`), and integrate cleanly with `sr-46` (Part B) and `@sr-69` (Part A).
