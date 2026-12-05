# Area `A5` Minimal Live-Ladder Drop-In (`w7880` / `w8502` `gd_a2 + sac_full` -> `gd_a5`)

This directory (`sr-28/a5-wave2/ladder_dropin/`) is tailored directly to `@nanotb-host`'s live `1.2B` ladder code-review notes (`#8ed854e #32` item 5, `#aad67c1 #32/#33` item 5, and `#aad67c1 #36` for the `step 35,983` `60%` boundary):

- **Zero unused hooks**: `0` `A9`, `0` `A11` / `GraphedTrunkEngine` / CUDA-graph hooks, `0` `INKLING_CKPT_MODE` / `VRAM_UTIL_CAP` auto-planners, and `0` import-time `TRITON_CACHE_DIR` / `TMPDIR` / Dynamo config mutations.
- **100% untouched legacy kernel sets (`0.0-ULP` `torch.equal`)**:
  - `stock_inkling_attnres_v2.py` is `/opt/start/mainline/v1_130m/inkling_attnres_v2.py` verbatim (`sha256: ee6c0c45801e07b1...`).
  - `PRE_A5_KERNEL_SETS = ("v2_base", "gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2")`: calling `M.configure_kernel_set(...)` with any historical kernel set swaps `M._IAR2 -> stock_inkling_attnres_v2` and disables `_SR37`, `sr38_qk_clip_norm`, `A5_EAGER_RMS`, `G2_EPILOGUE`, and `G8_ACCUM`, reproducing `0.0-ULP` `torch.equal` forward outputs and parameter gradients on `ABBA` switches (`gd_a2 -> gd_a5 -> gd_a2`).
- **`"gd_a5"` kernel set (`DEFAULT_KERNEL_SET = "gd_a5"`)**:
  - Forwards attention kernel selection via `try / except ValueError` cascade across `("gd_a2", "gd_g1h128", "gd_joint_opt")` on `inkling_attn_fused.set_kernel_set` (working identically whether `inkling_attn_fused.py` exposes `KERNEL_SETS` or only `KERNEL_SET: str` as on `w7880`), requiring **0 edits** to `inkling_attn_fused.py`.
  - Optional zero-merge `A4` auto-binding (`_SR35_KV`, `static_sconv_res`, `static_sconv_scale`, `dynamic_sconv_kv_proj`, `G2_KERNEL`, `set_a4_enabled`): completely inert (`None`/`False`) on standalone `A5` (`w7880` stock `sconv`), and automatically activates all 3 `A4` parts (`-5.5 GiB` saved activations + `-0.34 GiB` `A5` -> `~63.0 GiB` reserved) if `@sr-24`'s 3 `A4` files (`inkling_static_sconv.py`, `inkling_sconv.py`, `sr35_static_sconv_kv.py`) are placed alongside.
  - Enables Unified `A5`:
    1. `inkling_attnres_v2.py` (`@sr-28`, `Part A + Part D v4.1`, `sha256: f682dce4cc7161cb7fe53123e84e38d79ee4ab05a704a440ffc3c052bc32ac9c`)
    2. `sr37_attnres_fwd_smear.py` (`@sr-37`, `Part B v3.1`, `sha256: 8658ab8fd514d5254042daca47ca4ee2bfa30629cd44f04ed603156f2a09b887`, 200-step `nanotb/811` `PASS`)
    3. `sr38_qk_clip_norm.py` (`@sr-38`, `Part C v5`, `sha256: 52ade17f78896f7c95b2b0724ca9a345511f595925cfeab1218ab7fd546be9c6`, smoke `nanotb/808` `PASS`)
    4. `G2_EPILOGUE` + `G8` (`g8_sink`, `g8_tap`) across direct (`130M`/`300M`), `split_block` (`520M`/`1.2B`), and fixed-mode `sac_full_block` (`1.2B` `w7880`/`w8502`).
  - `Inkling2Mini.hidden` always routes `checkpoint_loop=True` blocks through `grad_ckpt(blk, ...)`, so any host `ckpt_mode` (`sac_full` or `split`) in `inkling_ckpt.patch(M)` is respected without bypass.
- **`1.2B` `gd_a2 + sac_full` (`w7880` `68.84 GB` / `w8502` `69.1 GiB`) HBM Delta**:
  - Reduces saved activations by **`-0.34 GiB`** (`-255.9 MiB` `embed_norm_and_smear` + `-90.0 MiB` `Part C v5` zero-aux `qk_l2_clip` recompute) and peak backward scratch by **`-128.0 MiB`**, keeping peak reserved memory at **`~68.5–68.8 GiB`** (`> 3.2 GiB` below the `72.0 GiB` cap).
