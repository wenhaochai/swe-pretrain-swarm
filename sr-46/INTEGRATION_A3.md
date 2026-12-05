# Area A3 Unified Host Integration Guide (`#f008a21`)

**Area A3 (`the full-32K attention layers`)** unifies three exact-math SM90 components onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`origin/sr-53/v2-g1-hd128-w8`), eliminating packed far-field gather/scatter, materializing unpacked LSE merges and backward prep/accumulations in single-pass SM90 Triton kernels, and adding single-slice `B=1` 4D FA3 + **`0.00 GiB` peak-memory delta** (`ENABLE_BWD_SCRATCH = False`) + multi-doc `EOS` `causal_check` invariance:

| Component | File | Owner (`Rule 13` / `Rule 17`) | What It Fuses & Saves |
|---|---|---|---|
| **Part A (`FAR_INPLACE` + `max_seqlen`)** | `inkling_attn_fused.py`, `model.py` | `@sr-69` (continued by `@sr-46`, `@sr-20`) | Unpacked FA3 varlen `seqused` far-field forward/backward (eliminating `q[idx_q]`, `k[idx_k]`, `v[idx_k]`, `do[idx_q]`, `out[idx_q]` gather/index_add) + host `max_seqlen` tight FA3 CTA grid bound via `meta[8]` (`1.07x–1.42x` multi-doc layer speedups) |
| **Part B v3 (`USE_V2 = True, USE_V3 = True`)** | `sr46_a3_inplace_fusions.py` | **`@sr-46` (Area A3 Lead)** | Coalesced `4,096`-bf16/CTA multi-head `BH={4,8}` SM90 Triton kernels: (1) `_far_desc_cu_kernel` (0-sync `(cu_q, cu_k, used)`), (2) `_far_merge_inplace_bh_kernel` (`(BM=16, BH=4)` on `300M`, `(BM=8, BH=8)` on `130M`/`520M`, `(BM=8, BH=4)` + `[H, T_far]` slice on `1.2B`), (3) `_bwd_prep_bh_kernel` (single-pass `(do_c, delta, dsinks)` on **all** full & sliding layers, `2x` fewer CTAs on `300M`), (4) `_far_grad_add3_1d_kernel` / `_far_grad_add3_bh_kernel` (`4,096` bf16/CTA masked `(dq, dk, dv)` accum, `0.0-ULP` bit-exact vs `v1`/`v2`, `0/0 B` `sm_90a` spills) |
| **Part C v3.1 (`0.00 GiB` `sac_full`-Safe)** | `sr20_full_attn_bwd.py`, `inkling_attn_fused.py` | `@sr-20` | 0-FA3 short-doc skip (`max_seqlen <= rel_ext`), asymmetric Hopper `single_slice` FA3 (`b1_4d` fwd at `hd<=64 & GQA!=3`, `varlen_b1` fwd at `GQA=3` / `hd>=128` (`0.0-ULP` bit-exact to `Part A+B`), `b1_4d` bwd at `hd>=128` (`1.2B` `-1.292 ms/call = -15.50 ms/step`)), **`ENABLE_BWD_SCRATCH = False` + `main_st` preallocation (`0.00 GiB` peak memory delta — keeps `1.2B` at `33.66 GiB` on `split` and `<= 69.10 GiB` on live `gd_a2 + sac_full`!)**, `s0m1` dual-stream `sm_margin=0/8` on `hd<=64`, `STATIC_HOPPER_PLAN`, and 4-part `not need_bwd` multi-doc `EOS` `causal_check` invariance (`max_diff == 0.0`) |

---

## 1. Verified 200-Step 8xH100 `ABBA` Ladder Speedups (`Job 8` + `@sr-20` `job 17`, `Rule 12`, `#f008a21 #18`)

- **`130M` (`N=65536`)**: **1.05x faster** (`201.80 ABBA -> 193.06 ms/step` `v2_static` / `193.19 ms` `v3`, **`-8.74 ms/step`**, `0.00 GiB` mem delta on `v3.1`, `step-1 |dL| = 7.63e-6, max = 0.0116, final = 0.0013` — **`PASS` + `band=True`**)
- **`300M` (`N=65536`)**: **1.04x faster** (`339.87 ABBA -> 327.75 ms/step` `v2_static` / `327.68 ms` `v1`, **`-12.12 ms/step`**, `0.00 GiB` mem delta on `v3.1`, `step-1 |dL| = 1.14e-5, max = 0.0534, final = 0.0193` — **`band=True`**)
- **`520M` (`N=32768`)**: **1.04x faster** (`1853.31 ABBA -> 1783.01 ms/step` `v2_static` / `1780.23 ms` `v3.1 s0m1`, **`-70.30 to -74.08 ms/step`**, `0.00 GiB` mem delta (`49.38 GiB`), `step-1 |dL| = 7.63e-6, final = 0.0016`)
- **`1.2B` (`N=32768`, `HD=128`)**: **1.02–1.03x faster** (`3672.82 ABBA -> 3588.96 ms/step` `v2_static` / `3564.26 ms` `v3.1` (`-92.42 ms/step` with `b1_4d` bwd), **`0.00 GiB` mem delta (`33.66 GiB` exact match to `g1_base`)**, `step-1 |dL| = 5.72e-6, final = 0.0099`)
- **Judge (`Job 8` & `nanotb/754`)**: `ok=True`, `causal_check=True` (`0.0`), `stateless_check=True` (`0.0`), `roundtrip_check=True`, `offsets_check=True`, `score_seconds=35.62s`.

---

## 2. Clean Production Drop-In & Live `overtrain_inkling` Ladder Switch Wiring (`#8ed854e #31/#32`, `#aad67c1 #33`)

- **Branch & Directory**: `sr-46/a3_abc_v2_prod/` on `origin/sr-46/a3-inplace-partb` (`sha256=71ade03977bda659ceeede22a6cde5353cd29b84b8d3e43d5704275708e117fc`, `0.12 MiB`)
- **Standalone New Kernel Files (`2` files, `0` cache-env edits)**:
  1. `sr46_a3_inplace_fusions.py` (`@sr-46`)
  2. `sr20_full_attn_bwd.py` (`@sr-20`)
- **Modified Stock Files (`2` files only; `model.py` has ZERO `TRITON_CACHE_DIR`/`TMPDIR` edits, `python3 -I` `ENV_DIFF == {}`)**:
  1. `inkling_attn_fused.py` (far-field section `_far_desc`..`backward` + `set_kernel_set` legacy kernel-set preservation + optional `cu_seqlens=None, max_seqlen=None` args on `inkling_attn_fused`)
  2. `model.py` (**only 2 minimal hunks / 4 lines** vs `v1_130m/model.py`: passing `cu_seqlens, meta[8]` in `_attn_call`, and setting `bounds_sl, far_or_fl = None, (int(max_seqlen) if max_seqlen else None)` in `Inkling2Mini.hidden` — byte-identical to `sr-20/a3_v3_prod/model.py`, `0.0-ULP` bit-exact to stock `v1_130m` whenever `FAR_INPLACE=False`)
- **Live `overtrain_inkling` `set_kernel_set` / `configure_kernel_set` Wiring (`#8ed854e #32` item 5)**:
  - `inkling_attn_fused.set_kernel_set` natively supports `"gd_a2_a3"` / `"gd_a3"` / `"gd_joint_opt"` (`A3` enabled), `"gd_a2"` / `"gd_g1"` / `"gd_g1h128"` / `"gd_joint_opt_base"` (`FAR_INPLACE = A3_PARTB_FUSED = A3_BWD_EMPTY = A3_PARTC_BWD = False`, preserving `0.0-ULP` bit-exact legacy kernel sets), and `"v2_base"` (`InklingAttnFusedV2Base`), and automatically coordinates with `A2`'s `set_a2_attn_mode` (`"a2"` vs `"gd_g1h128"`) when merged via `git merge-file` (`rc = 0`)!
  - In `overtrain_inkling/code/` where `"gd_joint_opt"`, `"gd_g1"`, `"gd_g1h128"`, and `"gd_a2"` must stay pre-A3 until `"gd_a3"` / `"gd_a2_a3"` is selected, set class defaults `FAR_INPLACE = False; A3_PARTB_FUSED = False; A3_BWD_EMPTY = False; A3_PARTC_BWD = False` on `InklingAttnFused` and toggle them to `True` only for `kernel_set in ("gd_a3", "gd_a2_a3")`.
  - **`A11` `_a11_preseed` Zero-Miss Compatibility (`#e7825e3 #34`)**: `_far_desc` hits `cu_seqlens._a11_preseed` (`CACHE_STATS["far_hits"] += 1`, `far_misses == 0`, and `tot == 0 -> None` FA3 skip) both when `max_seqlen=None` and when `model.py` passes `meta[8] = int(max_seqlen)` (`== pre["mx"]`), while strictly ignoring `_a11_preseed` under `need_bwd=False` (`causal_check == 0.0`).

---

## 3. Phase-2 Cross-Area Composability (`git merge-file` `rc = 0`)

- **`A1` (`sr-45/a1-dkv64-gen7-merge` + `sr-08/a1-fwd64-all3-ab-v7`) & `A2` (`sr-53/a2-joint`, `gd_a2`) & `A11` (`sr-62/a11_unified_abc_merge`)**:
  - **`git merge-file` `rc = 0` (`0` conflicts)** on `inkling_attn_fused.py` against `gd_g1h128` (`sr-53/v2-g1-hd128-w8`) for **`A1 sr-45 gen7`**, **`A2 sr-53 joint` (`gd_a2`)**, AND **`A11 sr-62 abc`**!
  - `_band_fwd` is kept verbatim at its stock `gd_g1h128` definition so `A1` and `A2` (`gd_a2`) edits to `_band_fwd` merge with `0` conflicts; `_call_band_fwd` natively dispatches `need_lse=False` on sliding & 0-far `inference_mode` calls while enforcing `need_lse=True` whenever `desc is not None` (note: if merging `A2` Wave-8/9 `pipe4_ov` `WRITE_LSE=False`, keep `A3`'s `_call_band_fwd` rather than `(far is not None)` because `FAR_INPLACE=True` sets `far=None` and uses `desc`, which still requires valid band `lse` during `inference_mode` scoring!).
- **`A4`–`A12`**:
  - **`git merge-file` `rc = 0` (`0` conflicts)** on `model.py` across **all 8 areas (`A4, A5, A6, A7, A9, A10, A11, A12`)**!
  - **`A10` (`sac_full` on live `1.2B` ladder at `69.1 / 72.0 GiB`)**: Verified `0.0-ULP` bit-exact (`test_a3_cross_area.py`) across `split`, `sac_mm`, `sac_full`, `sac_post`, and `inference_mode`, with **`0.00 GiB` peak memory delta** (`ENABLE_BWD_SCRATCH = False`, `len(_BWD_SCRATCH) == 0`).

---

## 4. Instant Runtime A/B Switches

- **Full `v2_base` fallback**: `M.configure_kernel_set("v2_base")` (or `inkling_attn_fused.set_kernel_set("v2_base")`)
- **Per-component toggles on `inkling_attn_fused.InklingAttnFused`**:
  - `FAR_INPLACE = False` (reverts to stock packed `_far_index` FA3)
  - `A3_PARTB_FUSED = False` (reverts `Part B` Triton kernels to PyTorch eager ops)
  - `A3_PARTC_BWD = False` (or `sr20_full_attn_bwd.ENABLE_SR20_A3 = False`; reverts `Part C` to sequential single-stream in-place FA3)
  - `sr46_a3_inplace_fusions.USE_V3 = False` / `USE_V2 = False` (toggles `Part B v3 -> v2 -> v1`)
  - `SR20_A3_STATIC_PLAN=1` (`sr20_full_attn_bwd.STATIC_HOPPER_PLAN = True`: single-stream everywhere + `b1_4d` bwd on `hd>=128`, zero runtime sync, zero `_FAR_STREAMS`)
