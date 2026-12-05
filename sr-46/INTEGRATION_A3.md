# Area A3 Unified Host Integration Guide (`#f008a21`)

**Area A3 (`the full-32K attention layers`)** unifies three exact-math SM90 components onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`origin/sr-53/v2-g1-hd128-w8`), eliminating packed far-field gather/scatter, materializing unpacked LSE merges and backward prep/accumulations in single-pass SM90 Triton kernels, and adding single-slice `B=1` 4D FA3 + static scratch + multi-doc `EOS` `causal_check` invariance:

| Component | File | Owner (`Rule 13` / `Rule 17`) | What It Fuses & Saves |
|---|---|---|---|
| **Part A (`FAR_INPLACE` + `max_seqlen`)** | `inkling_attn_fused.py`, `model.py` | `@sr-69` (continued by `@sr-46`, `@sr-20`) | Unpacked FA3 varlen `seqused` far-field forward/backward (eliminating `q[idx_q]`, `k[idx_k]`, `v[idx_k]`, `do[idx_q]`, `out[idx_q]` gather/index_add) + host `max_seqlen` tight FA3 CTA grid bound via `meta[8]` (`1.07x–1.42x` multi-doc layer speedups) |
| **Part B v2 (`USE_V2 = True`)** | `sr46_a3_inplace_fusions.py` | **`@sr-46` (Area A3 Lead)** | Coalesced multi-head `BH={4,8}` SM90 Triton kernels: (1) `_far_desc_cu_kernel` (0-sync `(cu_q, cu_k, used)`), (2) `_far_merge_inplace_bh_kernel` (in-place `[N,H,HD]` / slice `[T_far,H,HD]` LSE merge + transposed `[H,N]`/`[H,T_far]` `lse_hn`), (3) `_bwd_prep_bh_kernel` (single-pass `(do_c, delta, dsinks)` on **all** full & sliding layers, `5.96x–6.51x`), (4) `_far_grad_add3_1d_kernel` / `_far_grad_add3_bh_kernel` (unzeroed `empty_like` / static-slab masked `(dq, dk, dv)` accum, `0.0-ULP` bit-exact vs `v1`, `0/0 B` `sm_90a` spills) |
| **Part C v3 + `causal_check` Invariance** | `sr20_full_attn_bwd.py`, `inkling_attn_fused.py` | `@sr-20` | 0-FA3 short-doc skip (`max_seqlen <= rel_ext`), asymmetric Hopper `single_slice` FA3 (`b1_4d` fwd at `hd<=64 & GQA!=3` (`520M` `-4.24 ms/step`), `varlen_b1` fwd at `GQA=3` / `hd>=128` (`0.0-ULP` bit-exact to `Part A+B v2` on `130M`/`300M`/`1.2B`), `b1_4d` bwd at `hd>=128` (`1.2B` `-1.292 ms/call = -15.50 ms/step`)), static `_BWD_SCRATCH` slab, bwd-only dual-stream `band || far` (`ENABLE_DUAL_FWD=False`, `DUAL_WIN_RATIO=0.98`, `DUAL_MIN_SAVE_MS=0.15`), `SR20_A3_STATIC_PLAN`, dual-signature `v2`/`v3` compatibility, and 4-part `not need_bwd` multi-doc `EOS` `causal_check` invariance fix (`max_diff == 0.0`) |

---

## 1. Verified 200-Step 8xH100 Ladder Speedups (`Rule 12`, `#f008a21 #15`)

- **`130M` (`N=65536`)**: **1.04x faster** (`201.90 -> 193.35 ms/step`, **`-8.55 ms/step`** vs `gd_g1`, `step-1 |dLoss| = 7.63e-6`)
- **`300M` (`N=65536`)**: **1.04x faster** (`340.04 ABBA -> 328.27 ms/step`, **`-11.77 ms/step`** vs `ABBA` `gd_g1`, `step-1 |dLoss| = 1.14e-5`, `part_ab` `max=0.0140, final=0.0059`)
- **`520M` (`N=32768`)**: **1.04x faster** (`1851.03 ABBA -> 1782.94 ms/step`, **`-68.09 ms/step`** vs `ABBA` `gd_g1`, `step-1 |dLoss| = 7.63e-6`, `max=0.0382, final=0.0014`)
- **`1.2B` (`N=32768`, `HD=128`)**: **1.02x faster** (`3655.62 ABBA -> 3577.28 / 3579.79 ms/step`, **`-78.35 / -75.83 ms/step`** vs `ABBA` `gd_g1h128`, `step-1 |dLoss| = 5.72e-6`, `max=0.0287 / 0.0464, final=0.0039 / 0.0079`)
- **Judge (`nanotb/754`)**: `ok=True`, `causal_check=True` (`0.0`), `stateless_check=True` (`0.0`), `roundtrip_check=True`, `score_seconds=35.58s` across all `495` dev sessions.

---

## 2. Clean Production Drop-In (`0` Benchmark Files / Flags)

- **Branch & Directory**: `sr-46/a3_abc_v2_prod/` on `origin/sr-46/a3-inplace-partb` (also mirrored in `sr-20/a3_v3_prod/` on `origin/sr-20/a3-partabc-200`)
- **Standalone New Kernel Files to Copy Directly**:
  1. `sr46_a3_inplace_fusions.py` (`@sr-46`)
  2. `sr20_full_attn_bwd.py` (`@sr-20`)
- **Modified Stock Files (`2` files only; stock `train.py` needs `0` edits)**:
  1. `inkling_attn_fused.py` (far-field section `_far_desc`..`backward` + optional `cu_seqlens=None, max_seqlen=None` args on `inkling_attn_fused`)
  2. `model.py` (**only 2 minimal hunks** vs `v1_130m/model.py`: passing `cu_seqlens, meta[8]` in `_attn_call`, and setting `bounds_sl, far_or_fl = None, (int(max_seqlen) if max_seqlen else None)` in `Inkling2Mini.hidden`)

---

## 3. Phase-2 Cross-Area Composability (`git merge-file` `rc = 0`)

- **`A1` (`sr-45/a1-dkv64-gen7-merge` + `sr-08/a1-fwd64-all3-ab-v7`) & `A2` (`sr-53/a2-joint`, `sr-53/a2-dq128-w6`, `sr-19/a2-fwd128-gqa4`) & `A11` (`sr-62/a11_unified_abc_merge`)**:
  - **`git merge-file` `rc = 0` (`0` conflicts)** on `inkling_attn_fused.py` against `gd_g1h128` (`sr-53/v2-g1-hd128-w8`) for **`A1 sr-45 gen7`**, **`A2 sr-53 joint`**, AND **`A11 sr-62 abc`**!
  - `_band_fwd` is kept verbatim at its stock `gd_g1h128` definition so `A1` (`sr-08`) and `A2` (`sr-19` / `sr-53`) edits to `_band_fwd` merge with `0` conflicts; `_call_band_fwd` right above `_attn_fwd` natively dispatches `need_lse=False` via `_gl_pick("fwd", args)` for both `_accepts_need_lse` (`A1` `sr-08`) and `_supports_skip_lse` (`A2` `sr-19`/`sr-53`) on sliding & 0-far `inference_mode` calls while enforcing `need_lse=True` whenever `desc is not None` (`far_merge_inplace`).
- **`A4` (`sr-24`), `A5` (`sr-37`/`sr-28`), `A6` (`sr-41`), `A7` (`sr-25`/`sr-48`), `A9` (`sr-54`/`sr-36`), `A10` (`sr-42`/`sr-59` Wave-3.2), `A11` (`sr-62`/`sr-63`/`sr-64` Unified v6), `A12` (`sr-68`)**:
  - **`git merge-file` `rc = 0` (`0` conflicts)** on `model.py` across **all 8 areas (`A4, A5, A6, A7, A9, A10, A11, A12`)**!
  - **`A10` (`inkling_ckpt.py` / `sr43_sac_ckpt.py`)**: Verified `0.0-ULP` bit-exact (`test_a3_cross_area.py`) across `split`, `sac_mm`, `sac_full`, `sac_post`, and `inference_mode` (`hd=64 & 128`).
  - **`A11` (`sr62_a11_pipeline.py` / `sr63_cuda_graphs.py` / `sr64_startup_compile.py`)**:
    - `GraphedTrunkEngine` splits Super-Segments around full-attention `M._attn_call` (running eager between segments), so 100% of `A3` speedups compose additively (`vs_eager_a3v2 fwd == 0.0, bwd == 0.0`).
    - Supports `CACHE_STATS`, `preseed_bounds_cache`, and `cu_seqlens._a11_preseed` (`far_hits += 1`, `far_misses == 0` on `test_a11_fp32.py:422`).
    - *Note for `sr64_startup_compile.py:565`*: pass `cu_w` (`ia_mod.inkling_attn_fused(..., b_sl, b_win, r_ext, cu_w, N_warm)`) in `preselect_gl_state_rank0` so Rank-0 warmup exercises `FAR_INPLACE` rather than `_far_index` (and in `sr63_cuda_graphs.py:StaticTrunkMeta.refresh`, guard `build_far_index_from_meta` with `if not getattr(_IAF.InklingAttnFused, "FAR_INPLACE", False):`).
  - **`A12` (`a12_infer_attn.py`)**: `inkling_attn_fused` includes an optional `_A12_INFER` hook (`ENABLE_A12_PARTB`), so dropping `a12_infer_attn.py` into the directory activates `A3 + A12` with zero edits.

---

## 4. Instant Runtime A/B Switches

- **Full `v2_base` fallback**: `M.configure_kernel_set("v2_base")` (or `inkling_attn_fused.set_kernel_set("v2_base")`)
- **Per-component toggles on `inkling_attn_fused.InklingAttnFused`**:
  - `FAR_INPLACE = False` (reverts to stock packed `_far_index` FA3)
  - `A3_PARTB_FUSED = False` (reverts `Part B` Triton kernels to PyTorch eager ops)
  - `A3_PARTC_BWD = False` (or `sr20_full_attn_bwd.ENABLE_SR20_A3 = False`; reverts `Part C` to sequential single-stream in-place FA3)
  - `sr46_a3_inplace_fusions.USE_V2 = False` (toggles `Part B v2` multi-head `BH` back to `Part B v1`)
  - `SR20_A3_DUAL_FWD=1` (`sr20_full_attn_bwd.ENABLE_DUAL_FWD`: defaults to `False` in `Part C v3` so forward stays single-stream `0.0-ULP` bit-exact to `Part A+B v2` on `130M`/`300M`/`1.2B`)
  - `SR20_A3_STATIC_PLAN=1` (`sr20_full_attn_bwd.STATIC_HOPPER_PLAN = True`: zero-benchmark deterministic Hopper plan)
