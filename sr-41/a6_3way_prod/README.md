# `a6_packed_mlp`: Area A6 Step-Cached Packed BF16 MLP + Vectorized SM90 `softcap_swiglu`

Exact-math Area A6 (`#2562dc0`, Part C, `sr-41`) speedup on top of `/opt/start/mainline/v1_130m` + `G1` (`sr72_attn_gl2.py` + `sr53_attn_gl128.py`, `origin/sr-53/v2-g1-hd128-w8@5e97c0e4`):

- **`sr41_mlp_packed.py`**:
  - Step-cached packed `[2*I, D]` (`[wg; wu]`) and `[D, I]` (`wd`) BF16 weights refreshed once per optimizer step via a single `torch._foreach_copy_`, invalidated automatically via `model._ws_dirty`, `model.norm._version`, and per-layer parameter `(data_ptr, _version)` (`inference_mode` safe).
  - Replaces `9` separate GEMMs (`2` fwd + `5` bwd + `2` ckpt replay) + `L * n_micro * 3` per-step FP32->BF16 weight casts per layer-microbatch with `2-into-1` cuBLAS contractions (`h @ w_gu.T -> gu`, `dgu @ w_gu -> dh`, `dgu.T @ h -> dw_gu`) and `128-bit` (`v4.b32`) 2D-tiled SM90 Triton `softcap_swiglu` fwd/bwd (`37/40` regs, `0 B` spill across `I in {576, 2688, 3328, 5696}`).
  - Exposes `register_fwd_backend`, `register_bwd_backend`, `register_wgrad_backend` plug-in hooks for `@sr-39` (Gluon dual-projection fwd + epilogue) and `@sr-40` (Gluon fused `dout @ wd` + `softcap_swiglu_bwd` + FP32 `wgrad`).
- **`test_a6_mlp.py`**:
  - Exact IEEE-754 FP32 (`allow_tf32=False`) unit tests across all 4 ladder shapes (`130m, 300m, 520m, 1_2b`), `TRITON_INTERPRET=1` check, `aot_eager` `fullgraph=True` check, `inkling_ckpt` split-checkpoint & `ShardedInklingMuonH` step-cache refresh tests, offline `sm_90a` `ptxas` `0 B` spill / `v4.b32` verification, and on-device H100 4-shape microbenchmark.
