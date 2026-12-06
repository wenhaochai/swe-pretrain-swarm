# Minimal Surgical Host Port Guide — `sr-53` Area A2 Zero-Atomic Deterministic `dq` (`sr53_attn_dq128_det.py`, Step `41,980`)

Target: `1.2B` ladder `70%` switch window (`step 41,980`, `#aad67c1 #37/#38`) on top of live `gd_a2 + host sac_full + A4` (`scan_r32_u1_w1` pinned).

## 1. Summary & Invariants Satisfied (`#8ed854e #32` & `#aad67c1 #37/#38`)

- **1 new standalone Hopper Gluon module**: `sr-53/a2-w10-live60-det/sr53_attn_dq128_det.py` (`927` lines, `0` repo imports, `python3 -I` import-pure: zero `os.environ`, Dynamo, or Inductor mutations).
- **100% Zero-Atomic & Bitwise Deterministic `(dq, dr, dP)`**:
  - Replaces `dq_tmap_hp4`'s global L2 `tl.atomic_add` on `dP` (`NS = 128` stripes — the remaining non-deterministic attention backward op in `gd_a2`) with disjoint per-CTA workspace stripes `[264, 1024, 16]` (`16.88 MiB` cached FP32 buffer) reduced in fixed `c = 0 .. 263` order by `_reduce_dps_and_zero_kernel`.
  - **Warp-shuffle `q` + `do` register promotion** eliminates `32 KiB` `q_smem` + `do_smem` and all `QK^T` / `dO V^T` LHS SMEM reads, freeing `16 KiB` for a **3-slot `PW` circular TMA buffer `[3, 64, 16]`**.
  - **Visible `ValueError` on unsupported shapes**: raises `ValueError` visibly on `GQA % 2 != 0`, `HD != 128`, or `DR != 16` (`GQA == 1` dispatches cleanly to `dq_tma_hp1`).
- **Composability with `@sr-19` (`sr-19/HOST_PORT_A2_SR19.md`)**:
  - Orthogonal by op (`sr-53` touches only `op == "dq"`, `sr-19` touches only `op in {"fwd", "dkv"}`); combining both makes **100% of Area A2 (`fwd`, `dq`, `dkv`) zero-atomic on Hopper `sm_90a`**.

---

## 2. Two Drop-In Host Integration Options (`0`-Byte Diff on `model.py` Available)

### Option A — Separate `"gd_a2_dq_det"` Kernel Set (Keeps `"gd_a2"` 100% Untouched on `dq_tmap_hp4`)

1. Copy `sr-53/a2-w10-live60-det/sr53_attn_dq128_det.py` alongside `inkling_attn_fused.py`.
2. Apply `git apply sr-53/HOST_PORT_A2_DQ_DET_STEP41980.patch` (`git apply --check` verified against `live60` `inkling_attn_fused.py`).
   - Leaves import-time defaults (`KERNEL_SET == "gd_joint_opt"`, all `GL_* == False`) and `"gd_a2"` (`dq_tmap_hp4`) 100% untouched.
   - Enables `IAF.set_kernel_set("gd_a2_dq_det")` (or `IAF.set_a2_attn_mode("gd_a2_dq_det")` with **0-byte diff on `model.py`**).

### Option B — Minimal 15-Line In-Place Upgrade Inside `"gd_a2"` (`0`-Byte Diff on `model.py` & `train.py`)

Copy `sr53_attn_dq128_det.py` alongside `inkling_attn_fused.py`, add `_dq_w10_pw3_det` (`impls[19]`), and update:
```python
A2_LOCKED_DQ_BY_GQA = {8: 'dq_w10_pw3_det', 4: 'dq_w10_pw3_det', 2: 'dq_w10_pw3_det', 1: 'dq_tma_hp1'}
```

---

## 3. Offline Hopper `sm_90a` PTX, `ptxas -lineinfo -v`, & `cuobjdump --dump-sass` Audit (`sr-53/verify_sr53_dq_det_sm90a_ptx.py`)

Reproducible offline via `python3 -I sr-53/verify_sr53_dq_det_sm90a_ptx.py` (`7/7` unique compiled `sm_90a` cubins across `1.2B` `GQA=4` `sl=1/0` and secondary `GQA in {8, 2}` `sl=1/0`):

| Specialization | Kernel | Lang | Warps | SMEM (B / KiB) | `2 CTAs/SM` | Regs | Spills (st/ld B) | PTX Atomics | SASS Atomics |
|---|---|---|---:|---:|:---:|---:|---:|---:|---:|
| `1.2B` `dq` (`GQA=4`, `sl=1`, `HP=4`) | `_bwd_dq_kernel_w10_pw3_det` | Gluon | 4 | `114,832` (`112.14`) | **Yes** | 255 | **0 / 0** | **0** | **0** |
| `1.2B` `dq` (`GQA=4`, `sl=0`, `HP=4`) | `_bwd_dq_kernel_w10_pw3_det` | Gluon | 4 | `114,832` (`112.14`) | **Yes** | 254 | **0 / 0** | **0** | **0** |
| Secondary `dq` (`GQA=8`, `sl=1/0`, `HP=4`) | `_bwd_dq_kernel_w10_pw3_det` | Gluon | 4 | `114,832` (`112.14`) | **Yes** | 254 / 255 | **0 / 0** | **0** | **0** |
| Secondary `dq` (`GQA=2`, `sl=1/0`, `HP=2`) | `_bwd_dq_kernel_w10_pw3_det` | Gluon | 4 | `114,832` (`112.14`) | **Yes** | 255 / 255 | **0 / 0** | **0** | **0** |
| `dP` fixed-order stripe reducer (`N_CTAS=264`) | `_reduce_dps_and_zero_kernel` | Triton | 1 | `0` (`0.00`) | **Yes** | 20 | **0 / 0** | **0** | **0** |

---

## 4. Live `1.2B` (`gd_a2 + sac_full + A4`) 8xH100 Validation Jobs

- **Smoke (`Job 31`, queued with banked `14:46:20Z` queue age)**: `/workspace/sr53-a2-w10-live60-smoke.tar.gz` (`sha256: b0edcee57c339d1d453c220e8233a22be2ca732bee632e7d62ec08d40ac4c364`, `"smoke": true`, `preflight PASS 7/0`).
- **Pre-Packed 4-Arm x 200-Step ABBA (ready for `0 s`-gap submission on Smoke pass)**: `/workspace/sr53-a2-w10-live60-abba200.tar.gz` (`sha256: ccbaa6eaf944a8d711872ed54bcf2a5c81da87a95794250f55a8a082585adbd3`, `"seconds": 3600, "smoke": false`, `preflight PASS 7/0`) — runs `(gd_a2, gd_a2_dq_det, gd_a2_dq_det, gd_a2)` directly on `sac_full + A4` (`scan_r32_u1_w1` pinned) and reports both 40-step and 200-step `ms/step`, `AD / BC / AB / AC / DB / DC` parity, and `per_rank_reserved_gb` across all 8 ranks.
