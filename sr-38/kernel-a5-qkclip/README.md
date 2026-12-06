# `[KERNEL][A5]` Part C (`sr-38`): Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm (`Part C v6`)

Clean zero-benchmark production package implementing **`Part C v6`** of Area `A5` (`#786e5c9`):
- **Owned kernel file**: `sr38_qk_clip_norm.py` (`Part C v6`, `sha256: fc1e1cc5a67bf2ea596dc06fa82e7ad48a3cf76cf2a34abb44e6288873637d5e`)
- **Minimal `model.py` wiring (`sha256: facaf7114811e16de78e5575400ad9221266d61e59d86e5fd3191f19921a7627`)**: single self-contained `Part C` block inserted immediately after `def _full_attn_pre` (`line 898` of `v1_130m/model.py`, leaving lines `1..897` and `899..EOF` 100% untouched). **`#dbc99fe #25` Notes 1–5 verified**: inert at import (`is_enabled() == False`, `0` env/Dynamo mutations, isolated `sr38::*` custom-op namespace), `0` `tl.atomic_*` instructions, `0` runtime `except` clauses, **`PRE_A5_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2", "a2")`** + `PRE_A4_KERNEL_SETS` (`gd_a2` included) preserved, **`1147/1147` (`100%`) `git merge-file` `rc = 0` (`ast_ok = True`)** across all kernel-phase `A1..A12` branches, automatic orthogonal `A2 + sac_full + A4 + A5` composition (`static_sconv_kv_proj`, `static_sconv_kv`, `dynamic_sconv_kv_proj`, `dynamic_sconv_kv`), `-171 MiB` saved-activation savings on `1.2B` (`18` layers), `0` `state_dict` changes, and 100% signature-compatible drop-in replacement for `Part C v5` in `origin/sr-28/a5-wave2` & `origin/sr-28/a5-wave3`.

## What Changed in `Part C v6` (`v5 -> v6`)

1. **Decoupled 3-Branch (`Q` | `Rel` | `KV`) Heterogeneous Architecture (Forward & Backward)**:
   - Separates `Rel` (`DR = 16`) from `Q` (`HD = 64 / 128`) into its own `[BM_R=16, BH_R=4, DR=16]` branch (`1,024` elems/iter = `100%` `LDG.E.128` + `100%` `STG.E.128` with `4` warps, eliminating the coupled `BM=2, DR=16` width mismatch and saving up to `24` FP32 accumulator registers in backward).
2. **`300M` (`H=12, HD=64`) Full-Lane `[BM_Q=4, BH_Q=4, HD=64]` Backward & Forward**:
   - Replaces `BH=8` (`25%` masked-idle lanes on `pid_h=1` for `H=12`) with `BM_Q=4, BH_Q=4` (`GRID_QH=3`, `100%` active lanes across all CTAs).
3. **`1.2B` (`HD=128`) 3D `[BM_Q=2, BH_Q=4, HD=128]` Vectorized Backward**:
   - Replaces `v5`'s `[BM_Q=1, BH=4]` (`dqs_part` `1,792` splits -> `456` splits, `-75%` partial-buffer footprint & traffic) while keeping `REG:70–72` (`7` CTAs/SM, `0` spills, `100%` `LDG.E.128` & `STG.E.128`).
4. **Equalized Bytes/CTA Wave Balancing + `R_PART_BLOCKS16` Alignment Proof Under `do_not_specialize`**:
   - Matches per-CTA HBM bytes across all 3 branches (`Q_TILES = 2 * KV_TILES`) and proves 64-byte (`16` `fp32`) alignment of the `Rel` partition offset via `tl.cast(R_PART_BLOCKS16, tl.int64) * 16` without specializing on `N`, upgrading backward `ds_part` stores and dual-split `_reduce_q_rel_scales_kernel` loads to `100%` 128-bit vector transactions.

## `Part C v6` SM90 SASS Summary (`cuobjdump --dump-sass` & `--dump-resource-usage`)

- **Forward (`_het_qkv_rel_fwd_kernel`, `2` cubins across all `1 <= T <= 32768`)**:
  - `130M`, `520M`, `1.2B` (`slide` & `full`): **`REG:38` (`12` CTAs/SM = `75%` occupancy)**, **`STACK:0`**, **`0 B` shmem**, **`0` `BAR.SYNC`**, **`LDG=(11,0,0,0)` (`100%` `LDG.E.128`)**, **`STG=(8,0,0,0)` (`100%` `STG.E.128`)**.
  - `300M` (`slide` & `full`, `BM_Q=4, BH_Q=4`, `100%` active lanes): **`REG:35–38` (`12` CTAs/SM)**, **`STACK:0`**, **`0 B` shmem**, **`0` `BAR.SYNC`**, **`LDG=(10,1,0,0)`**, **`STG=(8,0,0,0)`**.
- **Backward (`_het_qkv_rel_bwd_kernel`)**:
  - `130M`, `520M`, `1.2B` (`slide` & `full`): **`REG:69–72` (`7` CTAs/SM)**, **`STACK:0`**, **`256 B` shmem**, **`1` `BAR.SYNC`**, **`LDG=(19,0,0,0)` (`100%` `LDG.E.128`)**, **`STG=(9,0,0,0)` (`100%` `STG.E.128`)**.
  - `300M` (`slide` & `full`, `BM_Q=4, BH_Q=4`, `100%` active lanes): **`REG:71` (`7` CTAs/SM)**, **`STACK:0`**, **`LDG=(18,1,0,0)`**, **`STG=(8,1,0,0)`**.
- **Dual-Split Scale Reduction (`_reduce_q_rel_scales_kernel`)**:
  - `130M / 300M / 520M / 1.2B`: **`REG:32–40` (`12` CTAs/SM)**, **`STACK:0`**, **`LDG=(36/20/18/18, 0, 0, 0)` (`100%` `LDG.E.128`)**.
- **Triton 3.6.0 `int == 1` Runtime-Binder Verified**: All 7 `@triton.jit` kernels pass `int == 1` runtime specialization binding with `0` errors and `0` spills.
