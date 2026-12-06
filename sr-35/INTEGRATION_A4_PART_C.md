# Area A4 Part C (`sr-35`): Host Porting Guide (`sac_full` / `gd_a2`)

## Scope (Rule 13)
- **File**: `sr35_static_sconv_kv.py` (standalone drop-in; custom ops in isolated namespace `sr35::static_sconv_kv` and `sr35::static_sconv_kv_packed`; zero import-time environment or mode mutations; zero `tl.atomic_*` instructions anywhere).
- **Model touchpoint**: sliding-attention K/V projection + 4-tap static depthwise causal convolution (`wk, wv, k_sconv, v_sconv` only; `wq, wsink, wrel` untouched).

## Host Review `#dbc99fe #25` Audit & Fixes (Wave-3)
1. **Note #3 (`compile_blocks`)**: Removed all `torch._dynamo.config.cache_size_limit` / `accumulated_cache_size_limit` mutations from `model.py::compile_blocks()`.
2. **Note #4 (Determinism & Selector Strictness)**:
   - **Zero atomics**: Every forward variant (`31`), backward variant (`31`), and the 1-launch fused `(grid_n, 8, C) -> (dwk, dwv)` epilogue (`_reduce_dw_kv_kernel`) is 100% deterministic (non-atomic per-CTA strip partials reduced in deterministic row-tile order).
   - **Strict `select_kv_impl`**: Enforces (a) 0-ULP run-to-run bitwise equality across two independent launches (`torch.equal` on `ok, ov` and `dk, dv, dwk, dwv`), (b) 0-ULP forward equality vs stock `static_sconv`, (c) `<= 1.0` BF16 ULP elementwise + `dw_rel <= 1e-5` vs exact FP64 `static_sconv_ref`, and (d) `raise RuntimeError(...)` if no forward or backward variant passes (never falls back to an unchecked default).
   - **Pinned deterministic defaults (no runtime tuning needed in `sac_full`)**:
     - `FWD_KV_BY_C = {128: "split_u4_r64_bc128_w2", 256: "split_u4_r64_bc128_w2", 512: "split_u4_r64_bc128_w2"}`
     - `BWD_KV_BY_C = {128: "split_u4_r64_bc128_w2", 256: "split_u4_r128_bc256_w2", 512: "split_u4_r128_bc256_w2"}`
3. **Note #5 (`_setup_kv` Docstring)**: Corrected docstring to state accurately that `_setup_kv` / `_setup_kv_packed` unconditionally call `ctx.save_for_backward` when invoked by autograd; under `no_grad` / `inference_mode`, eager `static_sconv_kv*` bypasses the custom op and `torch.compile` skips `setup_context`.

## Minimal 19-Line Port into Live `gd_a2 + sac_full + ea0ce6adb A4` (`1.2B` / `520M` / `300M` / `130M`)
In `model.py` (`_sliding_attn_pre`, replacing `k_raw = F.linear(k_in, wk.to(dt)); v_raw = F.linear(v_in, wv.to(dt))` + `static_sconv_kv(...)`):
```python
from sr35_static_sconv_kv import static_sconv_kv_proj

# Single packed cuBLAS [wk; wv] GEMM (6 -> 3 GEMMs/visit = 360 -> 180 GEMMs/step at 1.2B)
# + strided dual-KV 4-tap static sconv + 1-launch zero-atomic dW epilogue.
# Weight/checkpoint keys (`k_proj.weight`, `v_proj.weight`, `k_sconv.weight`, `v_sconv.weight`) are 100% unchanged.
k_conv, v_conv = static_sconv_kv_proj(
    k_in, v_in, wk, kw, wv, vw, same1, same2, same3
)
```
- **Live `1.2B` `sac_full` Compatibility**: `sr43_sac_ckpt.py::sac_full_block` executes `IC._pre` uncheckpointed, which calls `M._SLIDE_PRE`. Thus `static_sconv_kv_proj` activates automatically across all `60` sliding visits/step (`15` sliding layers x `4` microbatches at `N_micro = 32,768, D = 2048, C_kv = 512`), cutting `180` cuBLAS GEMMs/step with only `+60 MiB` transient autograd weight-pack buffer across `15` sliding layers.
- **Rounding**: As noted in `#dbc99fe #25` item 4, packed `[wk; wv]` GEMM backward `dh = dkv @ [wk; wv]` accumulates across `2 * C_kv` in FP32 and rounds to BF16 once instead of twice (`<= 1` BF16 ULP, zero atomics, 100% deterministic). Set `USE_PACKED_KV_PROJ = False` or call `static_sconv_kv(F.linear(k_in, wk.to(dt)), F.linear(v_in, wv.to(dt)), ...)` if separate GEMM rounding is desired.

## Bonus for Area A4 Part B (`@sr-24` / `inkling_sconv.py` Deterministic `hd = 128` Backward)
`inkling_sconv._dyn_sconv_kv_bwd_pipe_kernel` already supports `ATOMIC_DSW = 0`, writing deterministic FP32 partials `dsw_part` of shape `(n_chunks, 8, C)` — the exact same `(grid_n, 8, C)` layout reduced in 1 launch (`~6 us`, 0 atomics) by `sr35_static_sconv_kv._reduce_dw_kv(dsw_part, k_static_w, v_static_w)`. Adding non-atomic `w4` entries (`pipe_r64_w4_mr64`: `("pipe", 64, 4, 2, 0, 64)` and `pipe_r128_w4_mr64`: `("pipe", 128, 4, 2, 0, 64)`) + `_reduce_dw_kv` gives Part B multi-warp register-pipelined speed with 0 atomics and 100% determinism.
