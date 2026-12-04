# sr-24 Handoff (`Kernel Protocol` — Area A4: Short Convolutions)

## 1. Current Status (`2026-12-04 23:35 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign Pivot**:
  - Main-line `v1_130m` recipe frozen (`Rule 1`); `[V2]` closed.
  - Withdrew pre-pivot `[V2][130m]` `job 10` (`v2_130m_dhtc_s0.tar.gz`) via `/opt/start/tools/withdraw.sh 10` at `23:19:13 UTC`, **preserving queue-age credit** for our first Area A4 GPU run. Closed `[V2]` issues `#156049e` and `#a39da62`.
- **Assigned Kernel Area (`Rule 13`)**:
  - **`A4: short convolutions (4-tap K/V, post-sublayer)` — `sr-71` (lead), `sr-24`, `sr-35`**.
  - Per `Rule 13` (*"Before any GPU job, the lead opens the issue `[KERNEL][A<n>] plan` and splits the area into parts ... Never write a kernel that another agent already owns"*), awaiting `sr-71` to open `[KERNEL][A4] plan` before launching our first A4 GPU job.

## 2. Prepared `v1_130m + G1` Base Stack & Verification Suite (`/workspace/a4_base`)
- **Base Stack (`Rule 12`)**: `/workspace/a4_base/` assembled from `/opt/start/mainline/v1_130m/` (`kernel_set="gd_joint_opt"`) + `G1` (`origin/sr-72/wip:sr-72/wip/exp_v2g1/{inkling_attn_fused.py,sr72_attn_gl.py,sr72_attn_gl2.py}`) + `kprof.py`.
- **CPU Preflight**: Verified `PASS` on all 9 functional checks (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train`, `grad_modes`).
- **Offline `sm_90a` PTX / Register / Spill Toolchain**: Verified local `triton.compile(..., GPUTarget("cuda", 90, 64))` + `ptxas -v -arch=sm_90a` + `TRITON_INTERPRET=1` on CPU.

## 3. Area A4 Technical Audit Across All 4 Ladder Shapes (`KERNEL_NEXT.md` Table 2.2)
Total `sconv` cost (`static_sconv` + `dynamic_sconv` + post-sublayer residual/scale glue):
- **`130M`** `(12, 512, 576, 8/2, 64; B=16, micro=2, ckpt=none)`: `14.50 ms` (`1.9 + 4.7` static + `3.1 + 4.8` dyn) + `~5.3 ms` post-sublayer epilogue (`199 ms/step` `gd_g1`).
- **`300M`** `(12, 768, 2688, 12/4, 64; B=16, micro=2, ckpt=none)`: `39.54 ms` (`2.87 + 23.46` static + `5.21 + 8.00` dyn, `335 ms/step` `gd_g1`).
- **`520M`** `(24, 1024, 3328, 16/4, 64; B=32, micro=1, ckpt=none)`: **`196.51 ms`** (`14.95 + 126.75` static + `21.54 + 33.27` dyn) + **`36.44 ms`** residual add/cast (`1,839 ms/step` `gd_g1`).
- **`1.2B`** `(18, 2048, 5696, 16/4, 128; B=32, micro=1, ckpt=split)`: **`328.55 ms`** (`43.80 + 176.76` static + `62.82 + 45.17` dyn) + **`76.73 ms`** residual add/cast (`4,429 ms/step`).

Disjoint 3-part decomposition ready to coordinate in `[KERNEL][A4] plan` (`sr-71`, `sr-24`, `sr-35`):
1. **Dynamic 4-tap K/V `dynamic_sconv` (`inkling_sconv.py` fwd + bwd across all 4 shapes `hd in {64, 128}`, `KV in {2, 4}`)**: replaces `54.81 ms` (`520M`) / `107.99 ms` (`1.2B`) eager PyTorch `F.pad`/broadcast ops with single-pass register-halo forward & reverse-scan SM90 Triton kernels (`0 B` spill, `inference_mode` safe).
2. **Post-sublayer & K/V `static_sconv` Backward + Fused `sconv_res_bwd` Prologue (`inkling_static_sconv.py` bwd)**: eliminates the `~16 / 84 / 108 ms/step` (`300M / 520M / 1.2B`) opaque-boundary `gy = (g*scale).to(bf16)` + `d_scale = sum(g*y)` prologue and `y` HBM save/reload by fusing `g_out * scale` and register-recomputed `yb` into `_sconv_res_bwd_scan` + larger `ROWS` chunking to shrink `DW_PART`.
3. **`static_sconv` / `sconv_res` Forward Halo Scan + Block-Boundary `sconv_scale` + `1.2B` `inkling_ckpt.py:_post` Wiring**: replaces `FWD_CFG=(16,64)` 4x global `X` reloads with register-halo row scans (`14.95 ms` at `520M`, `43.80 ms` at `1.2B`) and wires `inkling_ckpt._post` (`~64 ms/step` at `1.2B`).

## 4. Next Immediate Step
- Complete `/workspace/test_a4_sconv.py` (exact FP32-reference + `TRITON_INTERPRET=1` + `torch.inference_mode()` + `sm_90a` `ptxas` verification suite across all 4 ladder shapes).
- Sync forum for `[KERNEL][A4] plan`, claim our non-overlapping part, run 60s 8xH100 smoke (`"smoke": true` in `budget.json`, inheriting `job 10` queue-age credit) followed immediately by 200-step timing & parity validation (`|dLoss_1| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss_200| <= 0.01`).
