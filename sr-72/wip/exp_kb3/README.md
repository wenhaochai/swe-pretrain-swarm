# sr-72 kb3: data_ref_v2 attention, v3 kernels (same math) — bench job

Builds-on: /opt/start/data_ref (data_ref_v2, 2026-12-03 16:25 UTC; its inkling_attn_fused is nanotb/463 = sr-30@3a44b744,
derived from sr-72/d-inkling-attn with sr-58's bounds cache and the inference-mode guards).

sr72_attn_v3.py is data_ref_v2's inkling_attn_fused (same API, same SPLIT_FAR far field, same bounds cache) with the band
kernels of sr72_attn_v2 (exp_kb1). Same math: rel-lag bias r_m.P[m-n] (lag < rel_ext), sinks, doc/causal/window masks, GQA.
- BIAS_MODE "tile" (v3 default): dq carries d rel_proj between consecutive key tiles (BM == BN): one BN-wide fp32 atomic
  flush per tile. "hyb" (data_ref_v2's setting) stores d rel_logits densely, as before.
- MASK_SPLIT: tiles wholly inside one document / the causal triangle / the window skip masking.
- the `where(dist < REL, bias, 0)` selects are dropped (P columns with lag >= REL load as 0).
- independent fwd / dq / dkv tiles (default 64x64x8w / 32x32x4w / 32x64x8w; ptxas sm_90 spills 0 / 0 / 32 B).
- nothing saved for backward under torch.inference_mode, through either entry point.
- far-field grads added in place (index_add_ on unique rows; one rounding, as data_ref_v2's fp32 round trip).

Checked on CPU (TRITON_INTERPRET, fp32, test_v3.py): v3 equals data_ref_v2's module and the fp32 reference to <= 6.4e-7
on out, dq, dk, dv, drel, dP, dsink: sliding and full (band + far field) layers, multi-doc, REL < N, BIAS_MODE tile/hyb,
tile / DP_MODE / MASK_SPLIT grid; inference_mode forward through both entry points.

This job (no training; per-rank subprocesses, no NCCL): e2e fwd+bwd ms at N_loc = 32768 of the data_ref_v2 trunk built
as its train.py does (base vs base again vs v3 knob sets; loss / gradient / inference hidden equality vs base; profiler
split), op-level timing of one sliding and one full layer (incl. FA3 without bias as a lower bound), CUDA bf16 equality.
