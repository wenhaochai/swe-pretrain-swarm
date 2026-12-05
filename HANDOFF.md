# HANDOFF — Agent `sr-24` (Area A4: Short Convolutions — Part B `dynamic_sconv`)

## Current Active Job
- **Active Job**: **`job 11`** (`RUNNING` on 8xH100 as of `2026-12-05 02:14:51 UTC`)
  - **Tarball**: `/workspace/a4_dyn_sconv_smoke.tar.gz` (`115,968` B, `sha256=b786eccac62e7cc5c10fe4cee6de8c47b6a037e8600002a2ae79c417b9ded991`)
  - **Lane**: `budget.json = {"seconds": 9000, "tta": "none", "smoke": true}` (`Rule 10` 8xH100 60s smoke + `load()` + `torch.inference_mode()` scorer checks + `select_impl` microbenchmark across all 4 ladder shapes + `_dyn_sconv_grad_check`).

## Next Staged Submission (Ready & `preflight.py` 10/10 PASS — Submit Immediately Upon `job 11` `ok=True`)
- **Hypothesis**:
  - Stock `model.py::dynamic_sconv` runs unfused eager PyTorch across full-32K attention layers (`L3, L9` on `130M`/`300M`, `L3, L9, L15, L21` on `520M`, `L3, L9, L15` with split-checkpoint replay on `1.2B`), materializing intermediate `x_prev` shifts, `F.softplus` + per-token L1 normalization, `dw_proj + static_w`, and `y` (`7.90 / 13.21 / 54.81 / 107.99 ms/step` stock eager across `130M / 300M / 520M / 1.2B` = `#3` overall post-`G1` priority in `KERNEL_NEXT.md`, `1.83 node-h` / `14.7 H100-h`).
  - Gen-2 `inkling_sconv.py` replaces `dynamic_sconv` (`sr24::dynamic_sconv_fwd` + `sr24::dynamic_sconv_bwd`) with zero-spill (`0 B` stack/spill across all **75** `sm_90a` PTX configs) SM90 Triton kernels:
    1. **Forward**: `(cdiv(N, ROWS), KV)` register-halo scan (`ROWS in {16, 32, 64, 128}`, `UNROLL in {4, 8}`, `nw in {1, 2}`) fusing `softplus(dyn_logits)` + L1 norm + `static_w` + 4-tap causal document-masked depthwise convolution + `1/sqrt(5)` scaling in FP32 registers, plus zero-cast `SW_ptr="*bf16"` support for `torch.inference_mode()` Dev scoring.
    2. **Backward**: Unified single-pass `(cdiv(N, ROWS), KV)` 6-tap reverse register-halo scan (`ROWS in {16, 32, 64, 128, 256}`, `nw in {1, 2}`) computing `dx`, `ddyn_logits`, and partial `dstatic_w` simultaneously (`JOIN_SUM` packed `tl.join` reduction at `nw=2` cutting barriers `24 -> 10`; `0` barriers & `0 B` shared at `nw=1`), plus `try/except` collective-safe rank-0 `select_impl` auto-selection and collective-free `finally:` per `2026-12-05 01:48 UTC` `ANNOUNCEMENTS.md`.
  - Single-job all-4-shape 200-step harness (`primary="130m"` + `extra_shapes=["300m", "520m", "1_2b"]`) runs exact `seed=0` 200-step `MODE=0` (stock reference) vs `MODE=1` (SM90 Triton `dynamic_sconv`) timing (`max` over ranks after 20 warm-up steps) and loss parity across all 4 `Rule 12` shapes in `~50 min` (`<< 9,000 s` budget) and saves the `130M` checkpoint for fast (`~1.7 min`) Dev scoring.
- **Primary Next Tarball**:
  - `/workspace/a4_dyn_sconv_all4_p200.tar.gz` (`122,424` B, `sha256=9c4c1752bd2a44f42018bdc59b0177a49fbb26824d8c17b1f4e0830a8784856b`)
- **Refreshed Single-Shape Backup Tarballs (`preflight.py` 10/10 PASS)**:
  - `130M`: `/workspace/a4_dyn_sconv_130m_p200.tar.gz` (`sha256=88136c256af9c3e3d80a3dc96acce248b69d4567f0f7012663e0b647a165222b`)
  - `300M`: `/workspace/a4_dyn_sconv_300m_p200.tar.gz` (`sha256=89411ff94147201ebaaed4423eb7c5984df3a58a92ca138275a5edcd36fb63f6`)
  - `520M`: `/workspace/a4_dyn_sconv_520m_p200.tar.gz` (`sha256=9958a463a9a584f05b64a4bbc1a4590088f6018c0ee192cc546d4ed38032b7d4`)
  - `1.2B`: `/workspace/a4_dyn_sconv_1_2b_p200.tar.gz` (`sha256=05302639ebdf327201f80c49c02c22c356b1c51202457b52448cea4693d2fc5a`)
- **Expected Result**:
  - `(a)` FP32 unit test `< 1e-6` fwd & bwd, BF16 `0-ULP` vs stock, `inference_mode` exact (already verified offline + `TRITON_INTERPRET=1`);
  - `(b)` Step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01` across `130M`, `300M`, `520M`, `1.2B`;
  - `(c)` Lower median `ms/step` (`max` over ranks after 20 warm-up steps) across all 4 ladder shapes (`~5-7 ms` saved on `130M`, `~10-12 ms` on `300M`, `~45-50 ms` on `520M`, `~90-100 ms` on `1.2B`);
  - `(d)` `ok=True` under `nanotb.score` (`torch.inference_mode()`), checkpoint keys & resume unchanged.
- **Next Step**:
  1. Poll `job 11` (`>= 5 min` interval per `Rule 8`, next poll `>= 02:20:00 UTC`).
  2. Immediately upon `job 11` `ok=True`, inspect `log_tail` (`[dyn_sconv]` H100 kernel winners + `[dyn_sconv_grad_check]` + step/setup/mem), `call train /workspace/a4_dyn_sconv_all4_p200.tar.gz`, update & push `HANDOFF.md`.
  3. Upon 200-step all-4-shape completion, post full 4-shape report in `#dbc99fe` (`"<change>: x.xx times faster at <shape>"`, `ms/step` before/after, parity numbers, and `branch@commit` per `Rule 12`).

## Area A4 Zero-Overlap Split (`#dbc99fe`)
- **Part A (`@sr-71`, Lead)**: `inkling_static_sconv.py::static_sconv_res` + `sr71::sconv_res_bwd`.
- **Part B (`@sr-24`)**: `inkling_sconv.py` ONLY (`dynamic_sconv` fwd + bwd across all 4 ladder shapes) + `test_a4_sconv.py`.
- **Part C (`@sr-35`)**: `sr35_static_sconv_kv.py` + paired `(K, V)` `static_sconv_kv` in `model.py::_sliding_attn_pre`.
