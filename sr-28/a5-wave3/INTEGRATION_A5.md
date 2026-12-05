# Area A5 Unified Host Integration Guide (`Wave-7` / `sr-28/a5-wave3`, `#786e5c9`)

**Area A5 (`norm & residual fusions: BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip`)** `Wave-7` (`sr-28/a5-wave3`) unifies all four exact-math SM90 kernel components plus **`G8` + `G9` boundary dual-output & pre-Jacobian backward fusion** onto `/opt/start/mainline/v1_130m` + `G1`/`G1h128`/`gd_a2` + `A10` (`sac_full` / `sac_mm` / `split`), while keeping `sr-28/a5-wave2` completely frozen per `Rule 17`:

| Component | File | Owner (`Rule 13`) | `sha256` | What It Fuses & Saves |
|---|---|---|---|---|
| **Part A + Part D v4.2 + G9** | `inkling_attnres_v2.py` | `@sr-28` | `ecd2b3faa5886e871be4b481504d44d0d5c4ec11dd168aa7be1fc4fe023beb5c` | Single-pass SM90 `tl.join/split` `_ar1_bwd`, `_ar3_bwd`, `_rms_bwd` (`0B` spill, exact SM90 `ctas == occ` across all `G8`+`G9` specs) + `G8` (`g8_sink`, `g8_tap`) zero-alloc backward accumulation + **`G9` (`emit_nbr=True`)** dual-output boundary `normed_br` forward & pre-Jacobian backward fusion (`0` boundary `unweighted_rms_norm_bf16` fwd/recompute/bwd launches, `0` extra saved tensors) |
| **Part B v4** | `sr37_attnres_fwd_smear.py` | `@sr-37` | `58948721b2850fdd7f720a0b43e1cea467e5a53a9dd0914dc3994609eb2d470a` | Loop-hoisted FP32 weights + `128`-bit `.v4.b32` (`LDG.E.128`/`STG.E.128`) `BlockAttnRes + 1x/3x RMSNorm` forward (`328/328` `sm_90a` `0B` spill, `2x` `_smear_fwd_kernel` occupancy) + `G9` `emit_nbr` epilogue + fused `embed_norm_and_smear` (`v3.1` 200-step + 4-shape `Rule 12` `PASS` in `nanotb/811`: `-254.7 ms/step` standalone on `1.2B`) |
| **Part C v5** | `sr38_qk_clip_norm.py` | `@sr-38` | `52ade17f78896f7c95b2b0724ca9a345511f595925cfeab1218ab7fd546be9c6` | `@torch.library.triton_op + wrap_triton` fused `(q, k, rel)` `qk_l2_clip + scale` fwd+bwd (`fw=1, bw=2` C++ launches, `0` Python callbacks, `0.00 MB` extra saved tensors, `0 B` SMEM, `0-BAR.SYNC` `HD=64` bwd, `40`-reg `12`-CTA/SM `1.2B` fwd; 8xH100 smoke `PASS` `nanotb/808`, `score_seconds = 21.78 s`) |
| **Trunk + `G2`/`G8`/`G9` + `A10` Bridge** | `prod/model.py` & `ladder_dropin/model.py` | Shared (`@sr-28`) | See `sr-28/a5-wave3/` | `G2_EPILOGUE` (`_ATTN_POST_RES`, `_MLP_POST_RES`), full `G8 + G9` across direct (`Block.forward`), `split` (`Block.forward_split_ckpt`), and `A10` (`sac_full`, `sac_mm`, `sac_mm_ns`, `sac_mm_ckpt`, `mlp_only`, `split_block`, `direct`), `PRE_A5_KERNEL_SETS` + `set_a5_enabled(...)` (`0.0-ULP` `torch.equal` `ABBA` return), and **`0` import-time environment or Dynamo mutations** |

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
| **`Part A + Part D v4.2 + G9`** (`inkling_attnres_v2.py`) | **`+0 B`** (`G9` reuses existing `rstd_p` / `block_residual` saved tensors while eliminating all 6 boundary `unweighted_rms_norm_bf16` fwd+bwd passes) | **`-128.0 MiB`** peak backward scratch (`_NQ_SCRATCH_BYTES` eliminated via single-pass `tl.join/split`) |
| **`Part B v4`** (`sr37_attnres_fwd_smear.py`) | `+0 B` on `BlockAttnRes`; **`-255.9 MiB`** on `embed_norm_and_smear` | **`-255.9 MiB`** saved activations |
| **`Part C v5`** (`sr38_qk_clip_norm.py`) | **`0.00 MiB` extra aux buffers** (recomputes norms in registers vs Inductor's `90 MiB` saved rstd/norm buffers on `_SLIDE_PRE`/`_FULL_PRE`) | **`-90.0 MiB`** saved activations |
| **`G2_EPILOGUE` + `G8` + `G9`** (`g8_sink`, `g8_tap`, `emit_nbr`) | `+0 B` saved across `fwd -> bwd` | Eliminates **`480` `134.2 MiB` autograd accumulation clones/step** + **`12` boundary norm launches/step** (`-170.7 GB/step` HBM traffic) |
| **Net Unified `A5` Delta on `gd_a2 + sac_full`** | **`-345.9 MiB` (`-0.34 GiB`)** | **`~68.5–68.8 GiB` reserved (`> 3.2 GiB` margin below `72.0 GiB` cap)** |
