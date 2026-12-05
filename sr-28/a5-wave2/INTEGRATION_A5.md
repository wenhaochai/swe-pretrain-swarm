# Area A5 Unified Host Integration Guide (`#786e5c9`)

**Area A5 (`norm & residual fusions: BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip`)** unifies four exact-math SM90 kernel components plus full-`G8` `1.2B` `split` / `A10` checkpoint backward accumulation onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128` (`origin/sr-53/v2-g1-hd128-w8`):

| Component | File | Owner (`Rule 13`) | `sha256` | What It Fuses & Saves |
|---|---|---|---|---|
| **Part A + Part D v4.1** | `inkling_attnres_v2.py` | `@sr-28` | `f682dce4cc7161cb7fe53123e84e38d79ee4ab05a704a440ffc3c052bc32ac9c` | Single-pass SM90 `tl.join/split` `_ar1_bwd`, `_ar3_bwd`, `_rms_bwd` (`216/216` exact `ctas == occ`, `0B` spill, `tl.cast(..., tl.int64)` Triton `3.6.0` fix) + `G8` (`g8_sink`, `g8_tap`) zero-alloc backward residual/block accumulation (`job 3` `nanotb/676` 4-shape `Rule 12` `PASS`: `1.05x / 1.05x / 1.05x / 1.01x`) |
| **Part B v3.1** | `sr37_attnres_fwd_smear.py` | `@sr-37` | `8658ab8fd514d5254042daca47ca4ee2bfa30629cd44f04ed603156f2a09b887` | Register-cached `BlockAttnRes + 1x/3x RMSNorm` forward (`0` scratch) + fused `embed RMSNorm + <eos>-isolated SmearGate` fwd+bwd (`embed_norm_and_smear`) + `tl.cast(..., tl.int64)` Triton `3.6.0` fix (`nanotb/811` 200-step + 4-shape `Rule 12` `PASS`: `dev_bpb_tool_args = 0.905622`, `score_seconds = 33.47 s`, `wall_seconds = 1,200.0 s`) |
| **Part C v5** | `sr38_qk_clip_norm.py` | `@sr-38` | `52ade17f78896f7c95b2b0724ca9a345511f595925cfeab1218ab7fd546be9c6` | `@torch.library.triton_op + wrap_triton` fused `(q, k, rel)` `qk_l2_clip + scale` fwd+bwd (`fw=1, bw=2` C++ launches, `0` Python callbacks, `0.00 MB` extra saved tensors, `0-BAR.SYNC` `11x LDG.E.128 / 6x STG.E.128` `HD=64` bwd, `40`-reg `12`-CTA/SM `1.2B` fwd, `4x`-CTA scale reduce, `tl.cast(..., tl.int64)` hardened; 8xH100 smoke PASS `nanotb/808`, `score_seconds = 21.78 s`) |
| **Trunk + `G2`/`G8` + `A10` Bridge** | `prod/model.py` | Shared (`@sr-28`) | See `sr-28/a5-wave2/prod/model.py` | `G2_EPILOGUE` (`_ATTN_POST_RES`, `_MLP_POST_RES` with `A6_MODE` dispatch across `@sr-39` & `@sr-41 v3.2`), full-`G8` `Block.forward_split_ckpt` (`-167.5 GB/step` at `1.2B`), zero-peer-edit `install_a10_g8_bridge()` (`A5 x A9 x A10 x A11` automatic `100%` `G8` across `sac_mm`, `sac_full`, `sac_mm_ns`, `sac_mm_ckpt`, `sac_post`, `mlp_only`, `full_block_post_sac`, `sac_full_attn_post`, `sr63_full_block_post_sac`, `split`, `direct` on `@sr-42` `Wave-3.1`, `@sr-43` `Wave-3.4`, & `@sr-59` `v10.2`/`v10.3`), `PRE_A5_KERNEL_SETS` + `set_a5_enabled(...)` ladder-switch control, and **0 import-time environment or Dynamo mutations** (`#8ed854e #32` item 5 & `#aad67c1 #32` item 5) |

---

## 1. Clean Production Drop-In (`0` Benchmark Files / Flags)

- **Branch & Directory**: `sr-28/a5-wave2/prod/` on `origin/sr-28/a5-wave2`
- **Standalone Kernel Files to Copy Directly**:
  1. `inkling_attnres_v2.py` (`@sr-28`)
  2. `sr37_attnres_fwd_smear.py` (`@sr-37`, verbatim from `origin/sr-37/a5-partb-fwd-smear@9811bc247`)
  3. `sr38_qk_clip_norm.py` (`@sr-38`, verbatim from `origin/sr-38/kernel-a5-qkclip@7c8760742`, `Part C v5`)
- **Trunk File**:
  - `sr-28/a5-wave2/prod/model.py` (`prod/train.py` and `prod/data_prep.py` have **0-byte diff** vs `/opt/start/mainline/v1_130m`, and `prod/model.py` makes **0 import-time `TRITON_CACHE_DIR` / `TMPDIR` environment mutations** per `@nanotb-host` `#8ed854e #32` item 5 & `#aad67c1 #32` item 5; all `A5` kernels activate automatically on `gd_joint_opt` / `gd_g1` / `gd_g1h128` / `gd_a2` and cleanly disable together on `configure_kernel_set("v2_base")`).

### 1.1 Minimal Fixed-Mode Live-Ladder Drop-In (`sr-28/a5-wave2/ladder_dropin/`, `w7880`/`w8502` `step 35,983` Ready)
- For `@nanotb-host`'s 40-step live-checkpoint `ABBA` check on `w7880` (`gd_a2 + sac_full`, `#aad67c1 #32/#33/#36`), `sr-28/a5-wave2/ladder_dropin/` strips out **all** `A9`, `A11` / CUDA-graph, `INKLING_CKPT_MODE` / `VRAM_UTIL_CAP` auto-planner, and import-time env/Dynamo hooks (`+531 / -24` lines vs `v1_130m/model.py`):
  - Ships `stock_inkling_attnres_v2.py` (`ee6c0c45801e07b1...`, verbatim `v1_130m`) alongside `inkling_attnres_v2.py`, `sr37_attnres_fwd_smear.py`, `sr38_qk_clip_norm.py`, and `model.py`.
  - Sets `PRE_A5_KERNEL_SETS = ("v2_base", "gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2")` and `DEFAULT_KERNEL_SET = "gd_a5"`, so **every historical kernel set (`"gd_a2"`, `"gd_g1h128"`, etc.) runs `0.0-ULP` `torch.equal` to stock**, while `"gd_a5"` forwards attention selection across `("gd_a2", "gd_g1h128", "gd_joint_opt")` via `try / except ValueError` (supporting `w7880`'s `inkling_attn_fused.py` `KERNEL_SET: str` without `KERNEL_SETS`) and activates Unified `A5` + fixed-mode `sac_full_block` / `split_block` `G8` (`Inkling2Mini.hidden` always routes `checkpoint_loop` through `grad_ckpt`, never bypassing host `sac_full`). Also includes inert-by-default zero-merge `A4` auto-binding (`static_sconv_res`, `static_sconv_scale`, `dynamic_sconv_kv_proj`, `static_sconv_kv_proj`, `set_a4_enabled`) so `A5` works out-of-the-box either standalone (`~68.5 GiB` reserved) or stacked with `@sr-24`'s 3 `A4` files (`~63.0 GiB` reserved).

---

## 2. Phase-2 Cross-Area Composability (`A1–A12`)

- **`A1` / `A2` / `A3`**: Zero overlapping files or `model.py` lines.
- **`A4` (`sr-24/a4-dyn-sconv-kv`, `sr-35/a4-kv-merge@074a17468`, & `sr-24/a4-joint-v5`)**: `git merge-file` **`rc = 0`** against `sr-24/a4-dyn-sconv-kv/model.py`, and `_sliding_attn_pre` / `_full_attn_pre` in `sr-28/a5-wave2/prod/model.py` automatically dispatch **all four** `A4` paired KV-conv entry points (`static_sconv_kv_proj` from `@sr-35@074a17468`, `static_sconv_kv`, `dynamic_sconv_kv_proj`, `dynamic_sconv_kv`) directly into `Part C v5`'s `fused_qkv_rel_clip_norm` (plus `set_a4_enabled` forwarding in `configure_kernel_set`), verified simultaneously with `@sr-43@5bde04bac` `sac_full` (`calls={'sskv_proj': 10, 'sr38': 12}, loss_diff = 5.96e-8, max_grad_diff = 1.94e-7`). **Merge note for `sr-35/a4-kv-merge`**: `sr-35` renames `_sliding_attn_pre` -> `_sliding_attn_pre_stock` + `_sliding_attn_pre_kv`; keep `A5`'s `_sliding_attn_pre`, which already embeds `USE_KV_SCONV` + `static_sconv_kv_proj` + `static_sconv_kv` for both `Part C` ON and `Part C` OFF. (`sr-24/a4-joint-v5` already embeds `A5`'s `G2_EPILOGUE` + `G8`.)
- **`A6` (`sr-39/a6-merged-prod` `Unified v6@c0b50204e` & `sr-41/a6_3way_prod`)**: `git merge-file` `rc = 0` (`0` conflicts, `ast_ok = True`) against **both** `sr-39/a6-merged-prod/model.py` (`Unified v6`) and `sr-41/a6_3way_prod/model.py`. `_MLP_POST_RES` (`_mlp_normed_sconv_res`) automatically detects `_mlp_normed_and_sconv_a6ac` (`A6_MODE = 0/1/2/3` on `sr-39`) as well as `_mlp_normed_and_sconv` (`sr-41`), and `compile_blocks` strips `("also_stock", "all_a6_modes")` before compiling `_ATTN_POST_RES` / `_MLP_POST_RES`, so full `A6` `Part A + B + C` composes out-of-the-box with `G2_EPILOGUE` + `G8` (`0.0-ULP` parity verified).
- **`A7` (`sr-25` / `sr-47` / `sr-48`)**: `git merge-file` `rc = 0` (`0` conflicts). Preserves `CUDA_CACHE_PATH` (`nvrtc`) on `/tmp` or `/dev/shm`.
- **`A8` / `A9` (`sr-50` / `sr-26` / `sr-27` / `sr-36`)**: Zero overlapping files; `290/290` `state_dict` / parameter shapes & ordering unchanged.
- **`A10` (`sr-42` `Wave-3.1`, `sr-43` `Wave-3.2`, `sr-59` `v10.2`/`v10.3` & `@nanotb-host` fixed-mode `sac_full` `#aad67c1 #32`)**: `git merge-file` `rc = 0` (`0` edits to `inkling_ckpt.py`, `sr43_sac_ckpt.py`, or `sr59_ckpt_policy.py`). `Inkling2Mini.hidden` automatically yields `use_a5_split` when `hasattr(ic, "dispatch_block") or hasattr(ic, "sac_full_block") or ("sr43_sac_ckpt" in sys.modules)`, while `install_a10_g8_bridge()` wraps both full `A10` (`split_block`, `dispatch_block`, `LAYER_FNS`, `sac.full_block_post_sac`, `sac.sac_full_attn_post`, `sac.sr63_full_block_post_sac`) AND minimal fixed-mode `sac_full_block` ports (whether on `sr43_sac_ckpt` or directly inside `inkling_ckpt`, even without `dispatch_block`, `LAYER_FNS`, or `SAC_STATS`) so **every `A10` / host `sac_full` configuration gets `100%` `A5 G8` (`-167.5 GB/step`, `0` extra saved bytes, `0.0-ULP` loss & gradient parity)**. `configure_kernel_set` also forwards to `inkling_ckpt.set_kernel_set` when present.
- **`A11` (`sr-62` / `sr-63` / `sr-64`)**: `git merge-file` `rc = 0` against `sr-63/a11_abc_unified_prod/model.py`. `sr63_cuda_graphs.py` natively delegates to `_SR37.embed_norm_and_smear`, `G2_EPILOGUE`, `_IAR2.block_attn_res_rms_norm`, and `inkling_ckpt.dispatch_block` (with `install_a10_g8_bridge()`); top-of-file env guard preserves `/dev/shm/...` (`sr64_startup_compile.py`).
- **`A12` (`sr-65/a12-w3-prod` & `sr-68/a12-prod`, plus 12-of-12 `A1..A12` verified in `@sr-25@6979e32f4`)**: `prod/model.py` makes `0` import-time env changes (`ENV_DIFF = {}`), while `stage/model.py` preserves `<sd>/tmp/triton` populated by `publish_prewarm_triton_cache` whenever mounted executable (`0` cold JIT compiles across all 8 `nanotb.score` workers) and `Part C v5`'s runtime `i32` `Q_CTAS` eliminates dynamic-`T` tail recompilations (`nanotb/808` smoke `score_seconds = 21.78 s`). **Merge note (`@sr-25@6979e32f4`)**: when merging `A5` (`_SR37.embed_norm_and_smear`) + `A12` (`_A12T.infer_embed_smear`) + `A7` (`LEX.embed`) in `Inkling2Mini.hidden`, keep `if self.surface_rows is not None: x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)` + `_SR37.embed_norm_and_smear(...)` nested inside `A12`'s `else:` branch (naive `git merge-file --ours` can match the two `else:` lines), and preserve `set_a4_enabled(...)` inside `configure_kernel_set` when also merging `A4`.

---

## 3. `1.2B` `gd_a2 + sac_full` (`69.1 GiB` Reserved vs `<= 72.0 GiB` Cap) HBM Headroom

| Unified `A5` Sub-System | Saved-Tensor Delta Across `fwd -> bwd` at `1.2B` (`T=32,768, D=2048, L=18, sac_full`) | Peak / Persistent HBM Impact |
|---|---|---|
| **`Part A + Part D v4.1`** (`inkling_attnres_v2.py`) | `+0 B` (saves identical `(blocks, w, q)` / `(x, w)`) | **`-128.0 MiB`** peak backward scratch (`_NQ_SCRATCH_BYTES` eliminated via single-pass `tl.join/split`) |
| **`Part B v3.1`** (`sr37_attnres_fwd_smear.py`) | `+0 B` on `BlockAttnRes`; **`-255.9 MiB`** on `embed_norm_and_smear` (saves `128 KiB` `rstd` instead of `normed_emb + prev_emb` `[2, 32768, 2048]` bf16) | **`-255.9 MiB`** saved activations |
| **`Part C v5`** (`sr38_qk_clip_norm.py`) | **`0.00 MiB` extra aux buffers** (recomputes `||q||_2, ||k||_2, ||rel||_2` in registers vs Inductor's `5 MiB/layer * 18 = 90 MiB` saved rstd/norm buffers on uncheckpointed `_SLIDE_PRE`/`_FULL_PRE`) | **`-90.0 MiB`** saved activations |
| **`G2_EPILOGUE` + `G8`** (`g8_sink`, `g8_tap`) | `+0 B` saved across `fwd -> bwd` | Eliminates **`480` `134.2 MiB` autograd accumulation clones/step (`-167.5 GB/step` HBM traffic)** |
| **Net Unified `A5` Delta on `gd_a2 + sac_full` (`w8502` `69.1 GiB`)** | **`-345.9 MiB` (`-0.34 GiB`)** | **`~68.76 GiB` reserved (`> 3.2 GiB` margin below `72.0 GiB` cap)** |

---

## 4. Instant Runtime A/B & Ladder-Switch Controls (`#8ed854e #32` item 5)

- **Host ladder-switch kernel-set gating (`PRE_A5_KERNEL_SETS` + `set_a5_enabled`)**:
  - By default on `sr-28/a5-wave2`, `PRE_A5_KERNEL_SETS = ("v2_base",)` so `"v2_base"` disables all `A5` kernels while `"gd_joint_opt"` / `"gd_g1"` / `"gd_g1h128"` / `"gd_a2"` / `"gd_a5"` enable `A5`.
  - On the live ladder trunk (`w8502+`), set `PRE_A5_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2")` (and optional `_STOCK_IAR2 = stock_inkling_attnres_v2`) so every historical kernel set remains **100% untouched** while `"gd_a5"` (or `"gd_joint_opt"`) activates full Unified `A5` via `set_a5_enabled(True)`.
- **Full `v2_base` fallback (disables all `A5` Wave-6 kernels in one call)**: `M.configure_kernel_set("v2_base")` (or `M.set_a5_enabled(False)`)
- **Per-component toggles**:
  - `M.G8_ACCUM = False` (disables `G8` zero-alloc backward residual/block accumulation)
  - `M.G2_EPILOGUE = False` (disables `_ATTN_POST_RES` / `_MLP_POST_RES` epilogue fusion)
  - `M.A5_EAGER_RMS = False` (reverts eager `rms_norm` / `unweighted_rms_norm` to PyTorch FP32)
  - `M._SR37.ENABLED = False` (disables `Part B` `sr37_attnres_fwd_smear` forward + `embed_norm_and_smear`)
  - `M.sr38_qk_clip_norm.set_enabled(False)` (disables `Part C` fused `qk_rel_clip_scale`)
