# Area A5 Unified Host Integration Guide (`Wave-7` / `sr-28/a5-wave3`, `#786e5c9`)

**Area A5 (`norm & residual fusions: BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip`)** `Wave-7` (`sr-28/a5-wave3`) unifies all four exact-math SM90 kernel components plus **`G8` + `G9` boundary dual-output & pre-Jacobian backward fusion** onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128`/`gd_a2` + `A10` (`sac_full` / `sac_mm` / `split`), while keeping `sr-28/a5-wave2` completely frozen per `Rule 17`:

| Component | File | Owner (`Rule 13`) | `sha256` | What It Fuses & Saves |
|---|---|---|---|---|
| **Part A + Part D v4.3 + G8 + G9** | `inkling_attnres_v2.py` & `host_port/sr28_attnres_a5.py` | `@sr-28` | `fa7efdb17087e423dfb98696254f90c1295441b0683c1d64faf9ff677aa30acc` (`7e07a9ab0`) | Single-pass SM90 `tl.join/split` `_ar1_bwd`, `_ar3_bwd`, `_rms_bwd` (`0` backward atomics, `0B` spill, exact SM90 `ctas == occ` across all `G8`+`G9` specs, `ENABLED=False` at import when loaded as `sr28_attnres_a5` alongside stock `inkling_attnres_v2.py`) + `G8` (`g8_sink`, `g8_tap`) zero-alloc backward accumulation + **`G9` (`emit_nbr=True`)** dual-output boundary `normed_br` forward (`regs=40/64`, `occ=6/4 CTAs/SM`) & pre-Jacobian backward fusion (`0` boundary `unweighted_rms_norm_bf16` fwd/recompute/bwd launches, `0` extra saved tensors) |
| **Part B v4** | `sr37_attnres_fwd_smear.py` | `@sr-37` | `58948721b2850fdd7f720a0b43e1cea467e5a53a9dd0914dc3994609eb2d470a` (`12fd8aec8`) | Loop-hoisted FP32 weights + `128`-bit `.v4.b32` (`LDG.E.128`/`STG.E.128`) `BlockAttnRes + 1x/3x RMSNorm` forward (`328/328` `sm_90a` `0B` spill, `2x` `_smear_fwd_kernel` occupancy) + `G9` `emit_nbr` epilogue + fused `embed_norm_and_smear` (`v3.1` 200-step + 4-shape `Rule 12` `PASS` in `nanotb/811`: `-254.7 ms/step` standalone on `1.2B`) |
| **Part C v5** | `sr38_qk_clip_norm.py` | `@sr-38` | `52ade17f78896f7c95b2b0724ca9a345511f595925cfeab1218ab7fd546be9c6` (`924f47144`) | `@torch.library.triton_op + wrap_triton` fused `(q, k, rel)` `qk_l2_clip + scale` fwd+bwd (`fw=1, bw=2` C++ launches, `0` Python callbacks, `0.00 MB` extra saved tensors, `0 B` SMEM, `0-BAR.SYNC` `HD=64` bwd, `40`-reg `12`-CTA/SM `1.2B` fwd; 8xH100 smoke `PASS` `nanotb/808` & `nanotb/822`, `score_seconds = 21.78 s` / `22.58 s`) |
| **Trunk + `G2`/`G8`/`G9` + `A10` Bridge** | `prod/model.py` & `ladder_dropin/model.py` | Shared (`@sr-28`) | See `sr-28/a5-wave3/` | `G2_EPILOGUE` (`_ATTN_POST_RES`, `_MLP_POST_RES`), full `G8 + G9` across direct (`Block.forward`), `split` (`Block.forward_split_ckpt`), and `A10` (`sac_full`, `sac_mm`, `sac_mm_ns`, `sac_mm_ckpt`, `mlp_only`, `split_block`, `direct`), `PRE_A4_KERNEL_SETS` & `PRE_A5_KERNEL_SETS` + `set_a5_enabled(...)` (`0.0-ULP` `torch.equal` vs `ea0ce6adb` + `sac_full` & `ABBA` `AD`/`BC` determinism), and **`0` import-time environment or Dynamo mutations** |

---

## 0. Surgical Host Port for Live `1.2B` `w7880` at `step 41,980` (`70%`, `#aad67c1 #37/#38` & `#dbc99fe #25`)

All five `#dbc99fe #25` & `#aad67c1 #37/#38` checklist items are verified:
1. **Zero backward atomics (`#dbc99fe #25` Note 1)**: `0` `tl.atomic_*` / PTX `atom.*` instructions across `inkling_attnres_v2.py` / `sr28_attnres_a5.py`, `sr37_attnres_fwd_smear.py` (`ENABLED` defaults to `False` at import), and `sr38_qk_clip_norm.py` (`sr38_qk_clip::qk_l2_clip_scale_fused` namespace — zero collision with live files). All `[D]` parameter-grad reductions use two-stage partial buffer + single-CTA reduction, so `AD` (`gd_a4` vs `gd_a4`) and `BC` (`gd_a5` vs `gd_a5`) have identical determinism up to FA3 backward's `~1.94e-4` floor.
2. **Nothing changes at import & side-by-side coexistence (`#dbc99fe #25` Note 2)**: Copy `host_port/sr28_attnres_a5.py` (`7e07a9ab0`), `sr37_attnres_fwd_smear.py` (`12fd8aec8`), and `sr38_qk_clip_norm.py` (`924f47144`) alongside `w7880`'s live files without overwriting stock `inkling_attnres_v2.py`. Importing `sr28_attnres_a5`, `sr37_attnres_fwd_smear`, and `sr38_qk_clip_norm` mutates **zero** environment variables (`ENV_DIFF == {}`), **zero** Dynamo settings, and defaults `sr28_attnres_a5.ENABLED = False` & `sr37_attnres_fwd_smear.ENABLED = False` until explicitly toggled.
3. **Zero `torch._dynamo.config` mutations (`#dbc99fe #25` Note 3)**: `ladder_dropin/model.py::compile_blocks` leaves `_dynamo.config.cache_size_limit` and `accumulated_cache_size_limit` untouched (`(8, 256) -> (8, 256)` verified).
4. **`A4` (`Part A + Part B + Part C`) active in BOTH `off` and `on` arms with deterministic `Part B` backward (`#dbc99fe #25` Note 4)**: `set_a4_enabled(True)` keeps `G2_KERNEL=True`, `G2_BOUNDARY=True`, `USE_KV_SCONV=True` on in both `gd_a4` (`off`) and `gd_a5` (`on`) and pins `inkling_sconv.BWD_IMPL[("kv", 4, 128)] = "scan_r32_u1_w1"` and `BWD_IMPL[(4, 128)] = "scan_r32_u1_w1"` (`0` `dw` atomic race).
5. **Supports BOTH host `sac_full` layouts (`#786e5c9 #30`)**: `install_a10_g8_bridge()` wraps `sac_full` whether registered under `inkling_ckpt.LAYER_FNS["sac_full"]` (Layout A) or assigned directly to `inkling_ckpt.split_block` with `MODE == "fused_split"`/`"split"` (Layout B).

### Surgical `w7880` Patch Using `host_port/sr28_attnres_a5.py` (without replacing `model.py` or stock `inkling_attnres_v2.py`)
1. Drop `host_port/sr28_attnres_a5.py` (`7e07a9ab0`), `sr37_attnres_fwd_smear.py` (`12fd8aec8`), and `sr38_qk_clip_norm.py` (`924f47144`) into the `w7880` code directory.
2. Add the 12-line toggle helper to `w7880`'s `model.py` (keeping stock `import inkling_attnres_v2 as _STOCK_IAR2` untouched at import):
   ```python
   import sr28_attnres_a5 as _A5_IAR2
   import sr37_attnres_fwd_smear as _SR37
   import sr38_qk_clip_norm as _SR38

   A5_ENABLED: bool = False

   def set_a5_enabled(flag: bool) -> None:
       global A5_ENABLED, _IAR2
       A5_ENABLED = bool(flag)
       _A5_IAR2.set_enabled(A5_ENABLED)
       _SR37.set_enabled(A5_ENABLED)
       _IAR2 = _A5_IAR2 if A5_ENABLED else _STOCK_IAR2
   ```
3. Route the 4 `A5` call sites when `A5_ENABLED` is `True` (identical to `sr-28/a5-wave3/ladder_dropin/model.py`):
   - `Inkling2Mini.hidden` embed norm + smear (`ladder_dropin/model.py:2125-2128`): `_SR37.embed_norm_and_smear(x_emb, self.embed_norm, self.smear_proj, self.smear_bias, same1, eps, act_dt)` when `A5_ENABLED and _SR37.use_triton(x_emb, 0)`.
   - `_sliding_attn_pre_fused` / `_full_attn_pre_fused` (`ladder_dropin/model.py:725-729, 775-779`): `_SR38.qk_l2_clip_scale_fused(q, k, rel, qk_clip, rel_clip, scale)` when `A5_ENABLED and _SR38.can_fuse_qk_clip(q, k, rel, qk_clip, rel_clip)`.
   - `Block` post-sublayer residual (`_attn_normed_sconv_res`, `_mlp_normed_sconv_res` in `ladder_dropin/model.py:854-882`): fuses `SublayerScale + residual` (`static_sconv_res` when `A4` `G2_KERNEL` is active).
   - `sac_full` `G8 + G9` (`install_a10_g8_bridge()` in `ladder_dropin/model.py:2065-2110`, or copy `ladder_dropin/model.py` directly): wraps `sac_full` with `g8_sink(b)` on `normed_blocks`, `emit_nbr=(G9_BOUNDARY and blk.is_block_boundary)` on attention `block_attn_res_rms_norm[_3way]`, `g8_tap(q_in, tap_q)` for `attn_out_gate`, and `dp_tap=tap_r` + `g8_tap(res, tap_r)` across the MLP boundary.
4. Toggle via `plan.json` (`"a5_fused": true`) or `ABBA` harness (`set_a5_enabled(False)` for `A, D` with `A4` ON + `scan_r32_u1_w1`; `set_a5_enabled(True)` for `B, C` with `A4 + A5` ON + `scan_r32_u1_w1`).

---

## 1. Two Clean Drop-In Layouts (`0` Benchmark Files / Flags)

### 1.1 Minimal Fixed-Mode Live-Ladder Drop-In (`sr-28/a5-wave3/ladder_dropin/`, `w7880`/`w8502` `step 35,983` Ready)
- Tailored directly to `@nanotb-host`'s live `1.2B` ladder code-review notes (`#8ed854e #32` item 5, `#aad67c1 #32/#33/#36` on `gd_a2 + sac_full` at `2.75 s/step`, `68.84 GB`):
  - **`0` unused hooks**: `0` `A9`, `0` `A11` / CUDA-graph hooks, `0` `INKLING_CKPT_MODE` / `VRAM_UTIL_CAP` auto-planners, and `0` import-time `TRITON_CACHE_DIR` / `TMPDIR` / Dynamo config mutations (`ENV_DIFF == {}`).
  - Ships `stock_inkling_attnres_v2.py` (`ee6c0c45801e07b1...`, verbatim `v1_130m`) alongside `inkling_attnres_v2.py`, `sr37_attnres_fwd_smear.py`, `sr38_qk_clip_norm.py`, and `model.py`.
  - Sets `PRE_A5_KERNEL_SETS = ("v2_base", "gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2")` and `DEFAULT_KERNEL_SET = "gd_a5"`, so **every historical kernel set (`"gd_a2"`, `"gd_g1h128"`, etc.) runs `0.0-ULP` `torch.equal` to stock** (`ABBA` `gd_a2 -> gd_a5 -> gd_a2` verified bit-exact on both `split_block` and `sac_full_block`), while `"gd_a5"` forwards attention selection across `("gd_a2", "gd_g1h128", "gd_joint_opt")` via `try / except ValueError` and activates Unified `A5` + `G8` + `G9` (`urn_calls: 4 -> 0` on `split_block`, `2 -> 0` on `sac_full_block`).
  - Inert-by-default zero-merge `A4` auto-binding (`static_sconv_res`, `static_sconv_scale`, `dynamic_sconv_kv_proj`, `static_sconv_kv_proj`, `set_a4_enabled`): works standalone on `w7880` (`~68.5 GiB` reserved) or stacked with `@sr-24`'s 3 `A4` files (`~63.0 GiB` reserved).

### 1.2 Full Phase-2 Multi-Area Production Drop-In (`sr-28/a5-wave3/prod/`)
- `prod/train.py` and `prod/data_prep.py` have **0-byte diff** vs `/opt/start/mainline/v1_130m`, `prod/model.py` has **`0` import-time environment mutations**, and `git merge-file` achieves **`rc = 0`, `ast_ok = True`** across `A4` (`sr-24`), `A6` (`sr-39` & `sr-41`), `A7` (`sr-47`), `A10` (`sr-42`, `sr-43`, `sr-59`), and `A11` (`sr-63`).

---

## 2. `1.2B` `gd_a2 + sac_full` (`w7880` `68.84 GB` / `w8502` `69.1 GiB` vs `<= 72.0 GiB` Cap) HBM Headroom

| Unified `A5` Sub-System | Saved-Tensor Delta Across `fwd -> bwd` at `1.2B` (`T=32,768, D=2048, L=18, sac_full`) | Peak / Persistent HBM Impact |
|---|---|---|
| **`Part A + Part D v4.3 + G8 + G9`** (`inkling_attnres_v2.py`) | **`+0 B`** (`G9` reuses existing `rstd_p` / `block_residual` saved tensors while eliminating all 6 boundary `unweighted_rms_norm_bf16` fwd+bwd passes) | **`-128.0 MiB`** peak backward scratch (`_NQ_SCRATCH_BYTES` eliminated via single-pass `tl.join/split`) |
| **`Part B v4`** (`sr37_attnres_fwd_smear.py`) | `+0 B` on `BlockAttnRes`; **`-255.9 MiB`** on `embed_norm_and_smear` | **`-255.9 MiB`** saved activations |
| **`Part C v5`** (`sr38_qk_clip_norm.py`) | **`0.00 MiB` extra aux buffers** (recomputes norms in registers vs Inductor's `90 MiB` saved rstd/norm buffers on `_SLIDE_PRE`/`_FULL_PRE`) | **`-90.0 MiB`** saved activations |
| **`G2_EPILOGUE` + `G8` + `G9`** (`g8_sink`, `g8_tap`, `emit_nbr`) | `+0 B` saved across `fwd -> bwd` | Eliminates **`480` `134.2 MiB` autograd accumulation clones/step** + **`12` boundary norm launches/step** (`-170.7 GB/step` HBM traffic) |
| **Net Unified `A5` Delta on `gd_a2 + sac_full`** | **`-345.9 MiB` (`-0.34 GiB`)** | **`~68.5–68.8 GiB` reserved standalone; `~63.0 GiB` stacked on Unified `A4` (`~9.0 GiB` margin below `72.0 GiB` cap)** |

---

## 3. Stacking Unified `A5` (`gd_a5`) on Live `1.2B` (`gd_a2 + sac_full + Unified A4`, `#aad67c1 #37/#38`)

Both `sr-28/a5-wave3/ladder_dropin/model.py` (`96 KB` minimal fixed-mode live-ladder drop-in) and `sr-28/a5-wave3/prod/model.py` (`Phase-2` multi-area production drop-in) bind all 3 `@sr-24` Unified `A4` modules (`inkling_static_sconv.py` `2af4404da`, `inkling_sconv.py` `384a137c5`, `sr35_static_sconv_kv.py` `494df3193`) out of the box with **zero edits** to any peer file:

1. **Drop-in files to copy alongside the host `w7880` / `A4` directory**:
   - `inkling_attnres_v2.py` (`7e07a9ab0`), `sr37_attnres_fwd_smear.py` (`12fd8aec8`), `sr38_qk_clip_norm.py` (`924f47144`), `stock_inkling_attnres_v2.py` (`14f40431a`), and `ladder_dropin/model.py` (or `prod/model.py`; or `host_port/sr28_attnres_a5.py` `7e07a9ab0` for side-by-side patching).
2. **Host setup & `sac_full` registration order**:
   ```python
   ic.patch(M)
   sac.install(ic, compile_helpers=True)
   ic.set_mode("sac_full")
   M.configure_kernel_set("gd_a5")  # installs G8+G9 wrapper into ic.LAYER_FNS["sac_full"] & sac.sac_full_block
   ```
3. **In-run `ABBA` toggle between `gd_a4` (`A4` only, `0.0-ULP` `torch.equal` to `ea0ce6adb`) and `gd_a5` (`A4 + A5 + G8 + G9`)**:
   ```python
   M.configure_kernel_set("gd_a4")  # stock_inkling_attnres_v2 + A4 ON + A5/G8/G9 OFF (0.0-ULP == ea0ce6adb)
   M.configure_kernel_set("gd_a5")  # Unified A4 + Unified A5 + G8 + G9 ON
   ```
   Verified `0.0-ULP` `torch.equal` across `h`, `loss`, and all parameter gradients against `ea0ce6adb:sr-24/a4-joint-v2-merge/model.py` + `gd_a2 + sac_full` (`eq_ea_drop=True`), `AD` (`gd_a4` vs `gd_a4`, `eq_AD=True`), and `BC` (`gd_a5` vs `gd_a5`, `eq_BC=True`), with `SAC_STATS["sac_full_visits"] == L * n_micro` (`18` on `1.2B`) and `split_visits == 0`.
