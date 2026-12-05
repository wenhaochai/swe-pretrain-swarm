# Area A3 Unified Host Integration Guide (`#f008a21` — Ready for `1.2B` `step 41,980` `70%` Switch)

**Area A3 (`the full-32K attention layers`)** unifies three exact-math SM90 components onto the live `w7880` stack (`gd_a2 + host sac_full + A4 [scan_r32_u1_w1]`), eliminating packed far-field gather/scatter, fusing unpacked LSE merges and backward prep/accumulations into single-pass SM90 Triton kernels (`0/0 B` spills), and adding single-slice Hopper FA3 + **`0.00 GiB` peak-memory delta** (`ENABLE_BWD_SCRATCH = False`) + optional `FA3_DETERMINISTIC` switch + multi-doc `EOS` `causal_check` invariance (`max_diff == 0.0`):

| Component | File | Owner (`Rule 13` / `Rule 17`) | What It Fuses & Saves |
|---|---|---|---|
| **Part A (`FAR_INPLACE` + `max_seqlen`)** | `inkling_attn_fused.py`, `model.py` | `@sr-69` (continued by `@sr-46`, `@sr-20`) | Unpacked FA3 varlen `seqused` far-field forward/backward (eliminating `q[idx_q]`, `k[idx_k]`, `v[idx_k]`, `do[idx_q]`, `out[idx_q]` gather/index_add) + host `max_seqlen` tight FA3 CTA grid bound via `meta[8]` (`1.07x–1.42x` multi-doc layer speedups) |
| **Part B v3 (`USE_V2 = True, USE_V3 = True`)** | `sr46_a3_inplace_fusions.py` | **`@sr-46` (Area A3 Lead)** | Coalesced `4,096`-bf16/CTA multi-head `BH={4,8}` SM90 Triton kernels: (1) `_far_desc_cu_kernel` (0-sync `(cu_q, cu_k, used)`), (2) `_far_merge_inplace_bh_kernel` (`(BM=16, BH=4)` on `300M`, `(BM=8, BH=8)` on `130M`/`520M`, `(BM=8, BH=4)` + `[H, T_far]` slice on `1.2B`), (3) `_bwd_prep_bh_kernel` (single-pass `(do_c, delta, dsinks)` on **all** full & sliding layers), (4) `_far_grad_add3_1d_kernel` / `_far_grad_add3_bh_kernel` (`4,096` bf16/CTA masked `(dq, dk, dv)` accum, `0.0-ULP` bit-exact vs `v1`/`v2`, `0/0 B` `sm_90a` spills) |
| **Part C v3.1 (`0.00 GiB` `sac_full`-Safe + `FA3_DETERMINISTIC`)** | `sr20_full_attn_bwd.py`, `inkling_attn_fused.py` | `@sr-20` | 0-FA3 short-doc skip (`max_seqlen <= rel_ext`), asymmetric Hopper `single_slice` FA3 (`varlen_b1` fwd + `b1_4d` bwd at `hd>=128` (`1.2B` `-1.292 ms/call = -15.50 ms/step`)), **`ENABLE_BWD_SCRATCH = False` + `main_st` preallocation (`0.00 GiB` peak memory delta — preserves `64.73 GiB` peak reserved on live `gd_a2 + sac_full + A4`!)**, `FA3_DETERMINISTIC` switch (`deterministic=True` to FA3 bwd), and 4-part `not need_bwd` multi-doc `EOS` `causal_check` invariance (`max_diff == 0.0`) |

---

## 1. Surgical Host Port onto Live `gd_a2 + host sac_full + A4` (`#aad67c1 #37/#38`, `#dbc99fe #25`)

- **Clean Diff Against Live Stack**: `sr-46/HOST_PORT_A3.patch` (`497` lines total; verified `git apply --check` `OK` against `gd_a2` `inkling_attn_fused.py` + `A4` `model.py`)
- **Port Directory**: `sr-46/a3_host_port/` (`sr46_a3_inplace_fusions.py`, `sr20_full_attn_bwd.py`, `inkling_attn_fused.py`, `model.py`)
- **All `#dbc99fe #25` Host Checklist Items Verified**:
  1. **Zero Import Side-Effects (Note 2)**: `FAR_INPLACE = False`, `A3_PARTB_FUSED = False`, `A3_BWD_EMPTY = False`, `A3_PARTC_BWD = False`, and `sr20_full_attn_bwd.ENABLE_SR20_A3 = False` at import; zero `os.environ` / `TRITON_CACHE_DIR` / `TMPDIR` mutations; verified via `_IMPORT_AUDIT` snapshot in `train.py`.
  2. **No Dynamo Config Mutation in `model.py` (Note 3)**: `torch._dynamo.config.cache_size_limit` is untouched in `model.py` (lives only in `train.py`).
  3. **`inkling_sconv` Paired `hd=128` Deterministic `scan_r32_u1_w1` (Note 4)**: Preserves `0`-atomic `scan_r32_u1_w1` (`('scan', 32, 1, 1, 2, 0)`) and never swallows accuracy-checked selector exceptions.
  4. **Explicit Activation Switch**:
     ```python
     # Enable Area A3 on top of live `gd_a2 + host sac_full + A4`:
     M.configure_kernel_set("gd_a2_a4_a3", size="1_2b")
     # (or directly: inkling_attn_fused.set_a3_enabled(True))
     # Optional deterministic FA3 bwd toggle:
     sr20_full_attn_bwd.FA3_DETERMINISTIC = True
     # Instant rollback to exact pre-A3 live stack:
     M.configure_kernel_set("gd_a2_a4", size="1_2b")
     ```

---

## 2. Live-Stack (`gd_a2 + host sac_full + A4`) Verification Harnesses (`sr-46/a3_v4_smoke` & `sr-46/a3_v4_live_200`)

- **`sr-46/a3_v4_smoke`** (`sha256=782c82dcd76f4c41e01684cf5d25319be4c5e039015f388b8847037d070c2cf9`):
  - `_IMPORT_AUDIT` zero-import-effect check,
  - `fp32_unit` vs dense FP32 reference + `short_eval` (`N=2304, 2333`) + in-process `False->True->True->False` toggle,
  - Full-32K/65K 3-way op bench on `gd_a2` (`a2_packed` vs `a2_a3` vs `a2_a3_det`) + rerun spread + cross parity + `scratch_entries == 0`,
  - `block_1_2b_sac_a4`: full `1.2B` `sac_full_block` (`gd_a2 + sac_full + A4 [scan_r32_u1_w1]`) forward/backward/`inference_mode` parity check,
  - 8-GPU `130M` `gd_a2_a4_a3` smoke training + checkpoint save.
- **`sr-46/a3_v4_live_200`** (`sha256=f18e72c9f24c343a8127eb5685c1ff0bc1e42f787439973c39ba7c05b0800b8e`):
  - **Runs `1.2B` (`gd_a2 + host sac_full + A4 [scan_r32_u1_w1]`) FIRST**:
    1. `live_off_200` (`gd_a2_a4`, 200 cold steps -> saves step-200 warm checkpoint),
    2. **6-arm 40-step warm `ABBA` (`steps 201..240`, `warmup_skip=10`)**: `warm40_off_A`, `warm40_a3_B`, `warm40_a3_C`, `warm40_off_D`, `warm40_a3det_E`, `warm40_a3det_F` — reporting `med_ms`, `peak_alloc_gb` & `peak_reserved_gb` (`MAX` over 8 ranks), `sd_l1_match`, rerun pairs (`A-D`, `B-C` vs `1.94e-04` live ceiling, `E-F`), and all cross pairs,
    3. `live_a3_200` + `live_off_200_2` (200-step cold `ABA` on `1.2B`),
  - Followed by 200-step `ABA` across `520M`, `300M`, `130M` on `gd_a2 + A4`, and 8-GPU judge `M.load()` `torch.inference_mode()` Dev scoring (`causal_check`, `stateless_check`).
