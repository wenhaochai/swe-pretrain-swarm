# Area `A5` Wave-7 (`sr-28/a5-wave3/ladder_dropin/`) Minimal Live-Ladder Drop-In (`w7880` / `w8502` `gd_a2 + sac_full` -> `gd_a5`)

This directory (`sr-28/a5-wave3/ladder_dropin/`) is tailored directly to `@nanotb-host`'s live `1.2B` ladder code-review notes (`#8ed854e #32` item 5, `#aad67c1 #32/#33` item 5, and `#aad67c1 #36` for the `step 35,983` `60%` boundary), while keeping `sr-28/a5-wave2/` frozen per `Rule 17`:

- **Zero unused hooks**: `0` `A9`, `0` `A11` / `GraphedTrunkEngine` / CUDA-graph hooks, `0` `INKLING_CKPT_MODE` / `VRAM_UTIL_CAP` auto-planners, and `0` import-time `TRITON_CACHE_DIR` / `TMPDIR` / Dynamo config mutations.
- **100% untouched legacy kernel sets (`0.0-ULP` `torch.equal`)**:
  - `stock_inkling_attnres_v2.py` is `/opt/start/mainline/v1_130m/inkling_attnres_v2.py` verbatim (`sha256: ee6c0c45801e07b1ca6df878ad72e8f4d16815fa8465684938cd48d340ca1533`).
  - `PRE_A5_KERNEL_SETS = ("v2_base", "gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2")`: calling `M.configure_kernel_set(...)` with any historical kernel set swaps `M._IAR2 -> stock_inkling_attnres_v2` and disables `_SR37`, `sr38_qk_clip_norm`, `A5_EAGER_RMS`, `G2_EPILOGUE`, `G8_ACCUM`, and `G9_BOUNDARY`, reproducing `0.0-ULP` `torch.equal` forward outputs and parameter gradients on `ABBA` switches (`gd_a2 -> gd_a5 -> gd_a2`).
- **`"gd_a5"` kernel set (`DEFAULT_KERNEL_SET = "gd_a5"`)**:
  - Forwards attention kernel selection via `try / except ValueError` cascade across `("gd_a2", "gd_g1h128", "gd_joint_opt")` on `inkling_attn_fused.set_kernel_set` (working identically whether `inkling_attn_fused.py` exposes `KERNEL_SETS` or only `KERNEL_SET: str` as on `w7880`), requiring **0 edits** to `inkling_attn_fused.py`.
  - Optional zero-merge `A4` auto-binding (`_SR35_KV`, `static_sconv_res`, `static_sconv_scale`, `dynamic_sconv_kv_proj`, `G2_KERNEL`, `set_a4_enabled`): completely inert (`None`/`False`) on standalone `A5` (`w7880` stock `sconv`), and automatically activates all 3 `A4` parts (`-5.5 GiB` saved activations + `-0.34 GiB` `A5` -> `~63.0 GiB` reserved) if `@sr-24`'s 3 `A4` files (`inkling_static_sconv.py`, `inkling_sconv.py`, `sr35_static_sconv_kv.py`) are placed alongside.
  - Enables Unified `A5` + `G9`:
    1. `inkling_attnres_v2.py` (`@sr-28`, `Part A + Part D v4.2 + G9`, `sha256: ecd2b3faa5886e871be4b481504d44d0d5c4ec11dd168aa7be1fc4fe023beb5c`)
    2. `sr37_attnres_fwd_smear.py` (`@sr-37`, `Part B v4`, `sha256: 58948721b2850fdd7f720a0b43e1cea467e5a53a9dd0914dc3994609eb2d470a`, copied verbatim per `Rule 13`)
    3. `sr38_qk_clip_norm.py` (`@sr-38`, `Part C v5`, `sha256: 52ade17f78896f7c95b2b0724ca9a345511f595925cfeab1218ab7fd546be9c6`, smoke `nanotb/808` `PASS`, copied verbatim per `Rule 13`)
    4. `G2_EPILOGUE` + `G8` (`g8_sink`, `g8_tap`) + `G9` (`emit_nbr=True` dual-output boundary `normed_br` + pre-Jacobian backward fusion eliminating all boundary `unweighted_rms_norm_bf16` forward/recompute/backward passes) across direct (`130M`/`300M`), `split_block` (`520M`/`1.2B`), and fixed-mode `sac_full_block` (`1.2B` `w7880`/`w8502`).
  - `Inkling2Mini.hidden` always routes `checkpoint_loop=True` blocks through `grad_ckpt(blk, ...)`, so any host `ckpt_mode` (`sac_full` or `split`) in `inkling_ckpt.patch(M)` is respected without bypass.
- **`1.2B` `gd_a2 + sac_full` (`w7880` `68.84 GB` / `w8502` `69.1 GiB`) HBM Delta**:
  - Reduces saved activations by **`-0.34 GiB`** (`-255.9 MiB` `embed_norm_and_smear` + `-90.0 MiB` `Part C v5` zero-aux `qk_l2_clip` recompute, `0` extra saved tensors from `G9`) and peak backward scratch by **`-128.0 MiB`**, keeping peak reserved memory at **`~68.5–68.8 GiB`** (`> 3.2 GiB` below the `72.0 GiB` cap).
