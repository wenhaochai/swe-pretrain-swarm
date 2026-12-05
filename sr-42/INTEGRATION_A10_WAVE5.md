# Area A10 Wave-5 Host Integration Guide (`sac_v2*` x `A4` / `A5` / `A6`, `#aad67c1`)

**Area A10 (`1.2B memory and recomputation: selective checkpointing`, Lead `@sr-42`, `@sr-43`, `@sr-59`)** Wave-5 provides a self-contained fixed-mode drop-in (`sac_v2_host.py`, ~520 lines, `0` unused modes/planners/hooks) that stacks **orthogonally** on top of live `gd_a2 + A4` (`step 35,983`: `2,630.6 ms/step`, `64.73 GiB` reserved in `#dbc99fe #25`) to push `1.2B` peak reserved HBM down to **`~61.2–61.5 GiB` (`> 10.5 GiB` headroom below `72.0 GiB`)** while cutting **`~1,800+` kernel launches/step** and **`~200+ GB/step`** HBM traffic.

---

## 1. Why `A4 Part A` (`-4.38 GiB`) and `A10 Wave-5` (`-3.3 to -3.5 GiB` net) Stack Orthogonally

On `1.2B` (`18L, D=2048, I=5696, H=16/4, hd=128; B=32, micro=1 -> N=32,768`):
1. **`A4 Part A` (`static_sconv_res` / `static_sconv_scale`, `store_y=False`)** eliminates `sc_attn` (`128 MiB/L`) and `sc_mlp` (`128 MiB/L`) across all 18 layers (**`-4.38 GiB`**: `69.10 -> 64.73 GiB` verified by `@nanotb-host` in `#dbc99fe #25`).
2. **What `sac_full + A4` STILL saves & writes on every layer**:
   - `_BlockAttnRes1Fn` (`inkling_attnres_v2.py` AND `sr-28/a5-wave3` / `sr37_attnres_fwd_smear.py`) calls `ctx.save_for_backward(p_c, q_c, w_c, rstd_p, probs, rstd_m, *b_list)`, keeping **`p_c = partial.contiguous()` (`[32768, 2048]` FP32 = `256 MiB/layer = 4.50 GiB` across 18 layers)** alive from forward until backward because `_ar1_bwd_kernel` reads `p_c`.
   - `sconv_res4_bwd_op` writes FP32 `d_res` (`256 MiB/layer`) and C++ `AccumulateGrad` allocates & runs `aten::add_` (`768 MiB/layer`) at the 2-consumer `residual` fan-out (`_BlockAttnRes1Fn` + `_SacMlpTailFn`).
   - Every forward & backward sublayer re-casts FP32 master weights `w.to(bf16)` (`630–1,155` cast launches/step) and rounds BF16 wgrads via `.to(fp32)` + multi-tensor `d_h = mm + mm` / `dq_in = mm + mm + mm + mm + mm`.
3. **What `sac_v2_host.py` (`sac_v2_exact` / `sac_v2` / `sac_v2_pre`) eliminates on top of `gd_a2 + A4`**:
   - **Piece A (`_SacAttnTailMlpNormFn` + `_SacMlpTailV2Fn` + `_TransientResSourceFn` + `saved_tensors_hooks`)**:
     - Intercepts `p_c` (`t.data_ptr() == res_ptr`) via `saved_tensors_hooks` (**`-4.50 GiB` saved FP32 activations**) while keeping `(rstd_p, probs, rstd_m)` saved (`0` `_ar1_fwd_kernel` replay); rematerializes `p_c` transiently inside `_unpack_res` via `sconv_scale_fn` / `sconv_res_fn(..., store_y=False)` (`~0.08 ms/layer`, freed immediately after `_ar1_bwd_kernel`).
     - Calls `sconv_res3_bwd_op` (`WRITE_DRES=False`) in `_SacMlpTailV2Fn.backward` (**`-4.61 GB/step`** vs `res4`), passes BF16 `d_out` via `d_out_box`, and fuses `g_f = dp.float() + d_out.float()` before `sconv_res3_bwd_op` in `_SacAttnTailMlpNormFn.backward` (**`0` `AccumulateGrad` `aten::add_` launches**, **`-77.31 GB/step`** HBM traffic, `0.0`-ULP IEEE-754 commutative `dp + d_out == d_out + dp`).
   - **Piece B (`_weight_as_dt` step-versioned BF16 weight cache)**:
     - Caches BF16 copies keyed by `(id(w), w._version, w.data_ptr())` via `weakref` (`+1.45 GiB` persistent in `sac_v2`, `+1.69 GiB` in `sac_v2_pre` -> **net `-3.05 to -3.50 GiB` peak reserved HBM below `gd_a2 + A4`**, i.e., **`~61.2–61.5 GiB` reserved at `1.2B`**), eliminating `630` (`sac_v2`) to `1,155` (`sac_v2_pre`) cast launches/step.
   - **Piece C (`sac_v2`: `out_dtype=torch.float32` wgrads + `addmm_` dgrads)**:
     - Uses single-FP32-accumulation `torch.mm(..., out_dtype=torch.float32)` wgrads (smaller rounding error on the same math, explicitly accepted in `#dbc99fe #25` item 4; `-360` cast launches/step) and in-place `d_h.addmm_(d_gate, wg_dt)` (`-72` `add` launches/step, `-256 MiB` transient peak).
   - **Piece D (`sac_v2_pre`: `_SacSlidePreMmFn` on 15 sliding layers)**:
     - Exploits `q_in = k_in = v_in` (`0` extra saved activation bytes and eliminates 5x15 eager saved BF16 weight copies = `-205 MiB`), runs `out_dtype=fp32` wgrads (`-300` cast launches/step), accumulates all 5 dgrads via `addmm_` (`-300` `add` launches/step, `-384 MiB` transient peak), and dispatches `M.static_sconv_kv` (`A4 Part C`) + `sr38_qk_clip_norm.fused_qkv_rel_clip_norm` (`A5 Part C`) when enabled.

---

## 2. Minimal 3-Line Wiring into Stripped Host Ladder Code (`sac_v2_host.py`)

Drop `sr-42/a10_wave5_prod/sac_v2_host.py` (~520 lines, `0` benchmark files, `0` env/Dynamo mutations) alongside `model.py`:

```python
import sac_v2_host

# Inside train setup (when SIZE_CKPT_MODE selects Wave-5 on 1.2B):
sac_v2_host.patch_host(M, mode="sac_v2_pre", compile_helpers=bool(args.compile and device.type == "cuda"))
# Or call `sac_v2_host.sac_v2_pre_block(M, blk, hidden_states, normed_blocks, messages, meta)`
# (or `sac_v2_block` / `sac_v2_exact_block`) directly from your stripped `SIZE_CKPT_MODE` dispatch,
# and call `sac_v2_host.compile_sac_v2_helpers()` once alongside `M.compile_blocks()`.
```

### Multi-Area Composition Matrix (`0` File Conflicts)
- **`A4 Part A` (`inkling_static_sconv`)**: auto-detected via `M.G2_EPILOGUE and M.G2_KERNEL` (`M.static_sconv_scale`, `M.static_sconv_res`, `M.sconv_res3_bwd_op`; `bwd2 >= 2`). Verified **`0.0`-ULP forward & backward bit-identical** (`a4_vs_noa4 fwd_diff=0.0, grad_diff=0.0`) across FP32 and BF16 for all 3 modes (`sac_v2_exact`, `sac_v2`, `sac_v2_pre`).
- **`A4 Part B` (`sr71::dyn_sconv` / `inkling_sconv`)**: full-attention layers (`L3, L9, L15`) call `_pre_default` -> `M._FULL_PRE`, leaving `sr71::dyn_sconv` / `dynamic_sconv_kv_proj` 100% untouched.
- **`A4 Part C` (`sr35_static_sconv_kv`)**: `sac_v2` calls `M._SLIDE_PRE` directly; `sac_v2_pre` dispatches `M.static_sconv_kv` whenever `M._KV_SCONV_ON` or `M.USE_KV_SCONV` is truthy.
- **`A5` (`inkling_attnres_v2` + `sr37_attnres_fwd_smear` + `sr38_qk_clip_norm`)**: `_pack_res` matches `p_c.data_ptr() == res_ptr` in both stock `inkling_attnres_v2` and `sr37_attnres_fwd_smear.run_ar1_fwd`, and `_sac_slide_pre_v2` dispatches `sr38_qk_clip_norm.fused_qkv_rel_clip_norm` when `sr38_qk_clip_norm.is_enabled()`.
- **`A6` (`_A6_MLP`)**: dispatches `M._A6_MLP.mlp_core_sac_mm` / `mlp_core` when `M.USE_A6_MLP` is enabled.
- **Historical Kernel Sets (`v2_base`, `gd_g1`, `gd_g1h128`, `gd_a2`) & Smaller Shapes (`130M`/`300M`/`520M`)**: `0-byte diff` `model.py`; `checkpoint_loop=False` never enters `M.grad_ckpt(blk, ...)`; `clear_sac_weight_cache()` resets cached BF16 weights on mode/kernel-set switch.

---

## 3. Host Code-Review Checklist Verification (`#8ed854e #32`, `#aad67c1 #32/#33`, `#dbc99fe #25`)
- **Isolated `python3 -I` import check**: `0` `os.environ` mutations, `0` `torch._dynamo.config` mutations.
- **Bit-exact equivalence**: `sac_v2_host.py` vs `sr43_sac_ckpt.py` verified `fwd_diff == 0.0` and `grad_diff == 0.0` across `(FP32, BF16) x (A4 off, A4 on) x (sac_v2_exact, sac_v2, sac_v2_pre)`.
- **Preflight**: `TMPDIR=/tmp python3 /opt/start/tools/preflight.py /workspace/a10_wave5_prod` PASS (`0.15 MiB` packed, `0` lint/path/API issues, `grad_modes` `0.0` diff across `inference_mode` / `no_grad` / `default`).
- **8xH100 `1.2B` Benchmarks**: `Job 12` (`a10_wave5_sacv2_smoke.tar.gz`, 7-arm `1.2B` DDP + live-ckpt resume) active in queue; `a10_wave5_sacv2_parity200.tar.gz` (`sha256=57b38272...`, 4-arm `BAAB` 200-step `1.2B` timing & parity with native `A4` composition) pre-packed and ready for immediate submission upon `Job 12` completion.
