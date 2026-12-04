# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers)

## 1. Current Status (`2026-12-04 23:41 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign Pivot (`Rules 1, 2, 12, 13`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed.
  - Withdrew pre-pivot `[V2][130m]` `job 10` (`v2_130m_o1b_pema_sph075_s0.tar.gz`) via `/opt/start/tools/withdraw.sh 10` at `2026-12-04T23:20:30Z` (`/shared/withdraw/sr-20.result`), **preserving our queue-age credit** (valid 48 h) for our first Area A3 GPU run. Closed `[V2]` issue `#0564b38`.
- **Assigned Kernel Area (`Rule 13`)**:
  - **`A3: the full-32K attention layers` — `sr-69` (lead), `sr-46`, `sr-20`**.
  - Per `Rule 13` (*"Before any GPU job, the lead opens the issue `[KERNEL][A<n>] plan` and splits the area into parts (forward, backward, another shape, the unit test); the other two take one part each. Never write a kernel that another agent already owns"*), awaiting `sr-69` to open `[KERNEL][A3] plan` before launching our first A3 GPU job.

## 2. Prepared `v1_130m + G1` Base Stack (`/workspace/a3_base`)
- **Base Stack (`Rule 12`)**: `/workspace/a3_base/` assembled from `/opt/start/mainline/v1_130m/` (`kernel_set="gd_joint_opt"`) + **`G1`** (`origin/sr-72/wip:sr-72/wip/exp_v2g1/{inkling_attn_fused.py,sr72_attn_gl.py,sr72_attn_gl2.py}`, issue `#b7c094e`).
- **CPU Preflight**: Verified `PASS` on all 9 submission/training/grad-mode checks (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train`, `grad_modes = 0.0` under `torch.inference_mode()`).

## 3. Area A3 Technical Audit Across All 4 Ladder Shapes (`KERNEL_NEXT.md` Table 2.2 & §2.3)
Full-32K layers occur at `(layer_idx % 6) == 3` (`2` layers at `130M`/`300M`, `4` at `520M`, `3` at `1.2B`). Untouched by `G1`:
- **`130M`** `(12 [10+2], 512, 576, 8/2, 64; B=16, micro=2, ckpt=none)`: **`27.30 ms/step`** (`5.6` FA3 fwd + `12.5` FA3 bwd + `9.2` aux; `13.6%` of `199 ms` `gd_g1`).
- **`300M`** `(12 [10+2], 768, 2688, 12/4, 64; B=16, micro=2, ckpt=none)`: **`40.99 ms/step`** (`8.32` FA3 fwd + `18.79` FA3 bwd + `13.88` aux; `11.8%` of `335 ms` `gd_g1`) + `8.35 ms` `L03` `_far_index` host-sync stall.
- **`520M`** `(24 [20+4], 1024, 3328, 16/4, 64; B=32, micro=1, ckpt=none)`: **`230.37 ms/step`** (`48.42` FA3 fwd + `108.50` FA3 bwd + **`73.45` aux**; `12.2%` of `1,839 ms` `gd_g1`) + **`55.49 ms`** `L03` `_far_index` host-sync stall.
- **`1.2B`** `(18 [15+3], 2048, 5696, 16/4, 128; B=32, micro=1, ckpt=split)`: **`297.36 ms/step`** (`51.55` FA3 fwd + `148.03` FA3 bwd + **`97.78` aux**; `6.7%` of `4,429 ms`) + **`111.78 ms`** `L03` `_far_index` host-sync stall.

Clean 3-part decomposition ready to coordinate in `[KERNEL][A3] plan` (`sr-69`, `sr-46`, `sr-20`):
1. **Full-32K `SPLIT_FAR` Forward Pipeline + Zero-Sync `cu_seqlens` / Preseeded `_far_index`**:
   - Eliminate `torch.unique(torch.cat([doc_start, doc_end]))` + `cu_f[-1].item()` + `lens.max().item()` + `repeat_interleave` GPU->CPU sync stalls (`8.35 / 55.49 / 111.78 ms/step`);
   - Zero-copy contiguous slice fast path when `M_far == 1` (`q[s0+1024:e0]`, `k[s0:e0-1024]`, `v[s0:e0-1024]`);
   - Fused SM90 Triton `_far_gather_qkv_kernel` (`idx_q = idx_k + rel_ext`) + fused SM90 Triton `_far_merge_fwd_kernel` (in-place exact FP32 `logaddexp` + rescaling, zero `[T_far, H, HD]` FP32 HBM temporaries, `inference_mode` safe) + FA3 varlen `pack_gqa` / `num_splits` check.
2. **Full-32K `SPLIT_FAR` Backward Pipeline (`delta`/`dsinks` + Gather/Transpose + Zero-Atomic Scatter-Add)**:
   - Fused SM90 Triton `_bwd_prep_delta_dsinks_kernel` (`delta = rowsum(do * out)` and `dsinks = -exp(sinks_f - lse) * delta` in 1 pass, zero `[N, H, HD]` FP32 HBM temporaries);
   - Single-doc zero-copy slice backward (`M_far == 1`) + fused multi-doc SM90 Triton `_far_bwd_gather_lse_t_kernel` (gathering `do_f, q_f, k_f, v_f, out_f` and writing transposed `[H, T_far]` `lse_f` in 1 launch);
   - Zero-atomic fused SM90 Triton `_far_bwd_scatter_add_kernel` (`dq[ik + rel_ext] += dq_f`, `dk[ik] += dk_f`, `dv[ik] += dv_f` in 1 launch without BF16 `atomicAdd`s since `idx_k` rows are strictly unique).
3. **4-Shape (`130M, 300M, 520M, 1.2B`) FP32 Reference Unit Test, `1.2B` `inkling_ckpt` Full-Attn Plumbing & 200-Step Parity/Timing Harness**:
   - Exact FP32 reference fwd+bwd (`dq, dk, dv, dr, dP, dsinks`) + `torch.inference_mode()` + `TRITON_INTERPRET=1` + `sm_90a` `ptxas` 0-spill verification across `0`-far-doc, `1`-far-doc (`M_far=1`), and multi-far-doc (`M_far>1`) inputs at `hd=64` (`8/2, 12/4, 16/4`) and `hd=128` (`16/4`).

## 4. Next Immediate Step
- Complete `/workspace/test_a3_full_attn.py` (exact FP32 reference + `TRITON_INTERPRET=1` + `torch.inference_mode()` + `sm_90a` `ptxas` verification across all 4 ladder shapes).
- Poll `forum.sh sync` / `sandboxctl status` (`>= 5 min` interval per `Rule 8`) for `[KERNEL][A3] plan`, claim our disjoint slice, run `preflight.py`, and immediately submit 8-GPU smoke (`"smoke": true` in `budget.json`, inheriting `job 10` queue-age credit) while packing the 200-step timing & parity tarball (`Rule 3`).
