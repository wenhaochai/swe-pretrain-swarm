# `sr-37`: Area A5 Part B — Persistent Single-CTA `AttnRes + RMSNorm` Forward (`1-way`, `3-way`, `STORE_AUX=False`) + Fused `<eos>`-`SmearGate` (`embed_norm_and_smear`)

Builds-on: `/opt/start/mainline/v1_130m` + `G1` (`sr-72/gl3-attn-1h`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`, `#b7c094e`) + `gd_g1h128` (`sr-53/v2-g1-hd128-w8`: `sr72_attn_gl2h.py`, `sr53_attn_gl128.py`).
Area: `A5: norm and residual fusions` (`sr-28` lead, `sr-37` Part B, `sr-38` Part C; `#786e5c9`).
Run mode: Rule 12 200-step `seed=0` parity & timing + full 8-rank NCCL DDP 4-ladder-shape (`130M`, `300M`, `520M`, `1.2B`) `ABBA` + `torch.inference_mode()` 32K forward `ABBA` (`sr37_ladder_bench.py`).

## Exact-Math Kernel Changes (Part B only; `_rms_norm_bwd_kernel`, `_ar1_bwd_kernel`, `_ar_nq_bwd_kernel`, and `inkling_ckpt.py` untouched)
1. **`sr37_attnres_fwd_smear.py` (new)**:
   - Persistent SM90 (`264–528` CTA) forward kernels with weight-resident register Hoisting across rows and zero register spills (`0B` spill stores/loads via `ptxas -v -arch=sm_90a` across all 4 ladder shapes `D in {512, 768, 1024, 2048}`, `NB in 0..8`, using `num_warps=16` for `BLOCK_D >= 1024` AttnRes):
     - `_rms_norm_fwd_kernel` & `_rms_norm_3way_fwd_kernel`: single-CTA 1-way and 3-way RMSNorm forward (`query_3 is None`), reading `x [N, D]` 1x instead of 3x and eliminating `torch.stack([wq, wk, wv])`.
     - `_ar1_fwd_kernel` & `_ar3_fwd_kernel`: single-CTA 1-way and 3-way `BlockAttnRes + RMSNorm` forward (`query_3 is not None`), reading `partial [N, D]` and `b_0..b_{NB-1} [N, D]` **1x** instead of **3x** (`LAYOUT_INTERLEAVED` selectable for zero-copy composition with `sr-28` Part A).
     - `STORE_AUX: tl.constexpr = False` fast path across all forward kernels (`rms_norm_bf16`, `unweighted_rms_norm_bf16`, `block_attn_res`, `block_attn_res_rms_norm`, `block_attn_res_rms_norm_3way`, `message_attn_res_all`, `embed_norm_and_smear`) dispatched outside `autograd.Function.apply` when `not (torch.is_grad_enabled() and any_requires_grad)` — `torch.inference_mode()` safe with zero auxiliary HBM writes.
   - Fused `embed_norm_and_smear` (`_smear_fwd_kernel` + `_smear_bwd_kernel` + `_EmbedNormSmearFn`): fuses `embed_norm` + `<eos>`-isolated `SmearGate` (`model.py:1316-1330`) into 1 multi-row CTA forward kernel (adjacent rows in registers, cross-row boundary only at row 0 of each tile) and 1 multi-row CTA backward kernel matching PyTorch `InputBuffer::add` pairwise `bfloat16` rounding (`0.0` RNE diff on fwd, `den`, `dproj`; `<= 4.8e-7` on `dbias`, `dx`).
2. **`inkling_attnres_v2.py`**: Forward & `STORE_AUX=False` dispatch wired to `sr37_attnres_fwd_smear` (toggleable via `sr37_attnres_fwd_smear.ENABLED`).
3. **`model.py`**: `Inkling2Mini.hidden` dispatches `embed_norm` + `SmearGate` to `_SR37.embed_norm_and_smear`.
