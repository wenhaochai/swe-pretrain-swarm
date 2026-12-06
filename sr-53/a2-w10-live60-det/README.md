# Area A2 (`head_dim = 128`, `1.2B`) Part A: Zero-Atomic Deterministic `dq_w10_pw3_det` (`gd_a2_dq_det`) on Live `gd_a2 + sac_full + A4`

## 1. Minimal Host Integration Surface (`1` standalone file + `1` surgical diff on `inkling_attn_fused.py`)

- **New standalone module**: `sr53_attn_dq128_det.py` (`927` lines, zero repository imports, zero `os.environ` / Dynamo / Inductor mutations).
  - `_bwd_dq_kernel_w10_pw3_det` (`HP = 2`, `BM = 32`, `BN = 64`, `NW = 4`):
    - **`2 CTAs/SM` (`8 warps/SM`, `114,832 B <= 116,224 B` SMEM)** and **`0` register spills** (`0 B` stack, `0 B` spill stores/loads).
    - **Warp-shuffle `q` + `do` register promotion** (eliminates `32 KiB` `q_smem` + `do_smem` + all `QK^T` / `dO V^T` LHS SMEM reads; frees `16 KiB` for a **3-slot `PW` circular TMA buffer `[3, 64, 16]`**).
    - **Zero global atomics & 100% bitwise determinism across ALL THREE `(dq, dr, dP)` outputs**: partitions `CTA`-local `dP` writes into disjoint `[NS_DP, 1024, 16]` workspace stripes (`NS_DP = min(32, cdiv(N, 32) * (H // 2))`) reduced in fixed `s = 0 .. NS_DP - 1` order by `_reduce_dps_and_zero_kernel` (eliminating `dq_tmap_hp4`'s global `tl.atomic_add` non-determinism on `dP` + cutting `dP` reduction traffic `4x` vs `NS = 128`).
    - Raises a visible `ValueError` on unsupported shapes (`GQA % 2 != 0`, `HD != 128`, `DR != 16`, or `N <= 0`); `GQA == 1` dispatches cleanly to `dq_tma_hp1`.
- **Surgical `inkling_attn_fused.py` diff** (~50 lines vs live `gd_a2` `inkling_attn_fused.py`; all other `sr19_*`, `sr70_*`, `sr53_*`, `sr72_*`, `inkling_sconv.py`, `inkling_static_sconv.py`, `sr35_static_sconv_kv.py`, `inkling_ckpt.py`, and `sr43_sac_ckpt.py` files are **0-byte identical** to live60):
  - Keeps import-time defaults 100% unchanged (`"gd_joint_opt"` with `GL_FWD = GL_DQ = GL_DKV = GL_HD128 = GL_DQ128 = GL_DKV_A2 = GL_FWD_A2 = GL_DQ_DET = False`).
  - Keeps `"v2_base"`, `"gd_joint_opt"`, `"gd_g1"`, `"gd_g1h128"`, and `"gd_a2"` (`dq_tmap_hp4`) 100% unchanged.
  - Adds `"gd_a2_dq_det"` (`A2_DET_LOCKED_DQ_BY_GQA = {8: 'dq_w10_pw3_det', 4: 'dq_w10_pw3_det', 2: 'dq_w10_pw3_det', 1: 'dq_tma_hp1'}`), plus 8-call `torch.equal` bitwise verification of `(dq, dr, dP)` inside `_gl_check`.

## 2. Live `1.2B` (`gd_a2 + sac_full + A4`) Benchmark & Parity Suite

- Default `1_2b` stack matches live `w7880` (`step 35,983 -> 41,980`):
  - `sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=True)` + `inkling_ckpt.set_kernel_set("gd_a2_a10")` + `inkling_ckpt.set_mode("sac_full")`.
  - `M.set_a4_enabled(True)` with `pin_deterministic_a4()` (`inkling_sconv.BWD_IMPL[("kv", 32768, 4, 128)] = "scan_r32_u1_w1"`).
  - Verifies `inkling_ckpt.STATS["custom_visits"] > 0`, `per_rank_reserved_gb` across all 8 ranks, 10-call bitwise `(dq, dr, dP)` determinism at `N=2,333` & `N=32,768`, and 4-arm `(gd_a2, gd_a2_dq_det, gd_a2_dq_det, gd_a2)` 40-step & 200-step ABBA timing and parity (`AD`, `BC`, `AB`, `AC`, `DB`, `DC`) with zero `torch._dynamo.reset()`.
