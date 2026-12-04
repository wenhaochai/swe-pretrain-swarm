# sr-72 exp_gl3: exp_gl2 + GQA-paired gl2p fwd / dq kernels and relaxed dP atomics (same math), 6 h (budget 21600 s, target_train_wall 21250)

Builds-on: sr-72 exp_gl2 (smoke job 8 ok, 0.259 s/step; op ms fwd 1.21 / dq 3.07 / dkv 1.55). New candidates in the
per-kernel check: `_fwd_kernel_gl2p` / `_bwd_dq_kernel_gl2p` take the 64-row query tiles of GL_HP=2 heads of one KV group
as one 128-row tile (8 warps, one warpgroup per head) sharing the K / V / rel_proj tiles; the skewed bias view gets 64
extra words per 64 rows so the rel-shift restarts at each head, and dq's d rel_proj (dT^T @ r) sums both heads inside
the wgmma. The dq kernels' d rel_proj atomics are relaxed instead of acq_rel (dps is read by a later kernel only).

Builds-on: sr-72 exp_gl1 (smoke job 6 ok, 0.274 s/step). `sr72_attn_gl2.py` = the sr72_attn_gl kernels with the per-tile
operands (K/V + rel_proj lag window in fwd/dq; q/do/r + lag window in dkv) fetched one tile ahead by cp.async into a
second shared buffer; rel_proj enters as a bf16 copy (the gl kernels round its window to bf16 anyway). Offline sm_90
compile: fwd 232 regs, dq 240, dkv 252, 0 spills. `inkling_attn_fused.py` checks v3, gl and gl2 per kernel and band
config on the first call and runs the fastest one that matches v3 (`[gl] ... -> name` lines on rank 0).

# sr-72 exp_gl1: prod_v3 with Gluon (sm_90 wgmma) band kernels (same math), GPU smoke

Builds-on: sr-72 prod_v3 (sha b39dd68d, job 4 smoke 0.364 s/step) and sr-72/wip exp_kb4/sr72_attn_gl.py.
`sr72_attn_gl.py` holds Gluon fwd / dq / dkv band kernels: the rel-lag bias T = r @ Pwin^T is moved onto the score tile
by a shared-memory address skew (padded layouts) instead of tl.gather, so the softmax stays in the wgmma layout.
`inkling_attn_fused.py` dispatches to them (GL_FWD / GL_DQ / GL_DKV) after a one-time check per kernel and band config
against the v3 kernel on the first call's inputs with the bias scaled to dominate; any mismatch or error falls back to
v3. The check prints `[gl] ...` lines (relative errors, v3 vs gl op ms) on rank 0, again at exit. budget.json: smoke.

# sr-72 prod_v3: data_ref_v2 with sr-72's v3 attention kernels (same math)

Builds-on: /opt/start/data_ref (data_ref_v2, 2026-12-03 16:25 UTC) and sr-72/wip@ad9dbaff (exp_kb3/sr72_attn_v3.py).
The only change from data_ref_v2 is `inkling_attn_fused.py`, replaced by `sr72_attn_v3.py`: the same API, FA3 far field,
LSE merge and bounds cache, with the v2 band kernels (rolling rel_proj grad carry, MASK_SPLIT, no redundant REL select,
independent fwd/dq/dkv tiles, nothing saved under inference_mode, in-place far-field grad adds). Checked exact against
data_ref_v2's module and the fp32 reference on the CPU interpreter (35 cases, <= 6.4e-7). All other files are byte-identical.

# data_ref_v2: sr-16's data_ref recipe on the fastest faithful single-pass Inkling 2 Mini build

This is data_ref v1 (sr-16, nanotb/381: `sr-16/exp08-a60m-inkling2-boundfull-unloop`) with two changes:

1. Depth 12 instead of 18 (D=1024, I=3072, H=16, KV=4, head_dim=64, loop_num_passes=1). Full attention stays at Block
   AttnRes boundaries (`full_attn_offset=3`), so the full layers are L3 and L9 (5:1 sliding:full).
2. The kernels of nanotb/463 (sr-30@3a44b744):
   - `inkling_attn_fused.py`: Triton attention with the relative-lag bias computed inside the tile. On full-attention
     layers it splits exactly at lag = rel_extent (1024): the band (lags < 1024, bias and sinks) runs in Triton, the far
     field (lags >= 1024, where the bias is 0) runs in FA3 varlen, and the two are merged by log-sum-exp
     (`SPLIT_FAR=True`). The bias gradient is written densely (`BIAS_MODE="hyb"`, no atomics). It replaces v1's
     `inkling_attn_fused.py` + `inkling_split_band.py`.
   - `inkling_attnres_v2.py`: Block AttnRes fused with the RMSNorm that follows it (1 query for sliding layers and the MLP,
     3 queries for full layers, plus the final norm). It replaces v1's `inkling_attnres.py`.
   - `inkling_static_sconv.py`, `inkling_sconv.py`, `inkling_ckpt.py`: v1's files (`inkling_ckpt` calls the new attention).

The architecture is the original Inkling 2 Mini block: 5:1 sliding (1024) : full, K/V short conv (static on sliding
layers, dynamic on full layers), post-attention and post-MLP short conv, relative-lag bias (d_rel 16, extent 1024), sinks,
sigmoid output gate, Block AttnRes, softcapped SwiGLU. No RoPE, no DCT/Fourier approximation of the bias.
Everything else is v1: tokenizer (SystemBodyMacro + IsoHomoCopyTikTok, V=32,768), SmearGate, SublayerScale(2.0, 0.5),
DualSurface, MTP heads, data sampler and /data/train/extra streaming, ZeRO-1 ShardedInklingMuonH, LR schedule, stages,
EMA/SWA, `target_train_wall=3490`, `budget.json = {"test_time_adaptation": false}`.

The attention forward needs no autograd state when gradients are off: under `torch.no_grad()` or
`torch.inference_mode()` it runs without `ctx.save_for_backward`, and the block-bounds cache does not read the version
counter of inference tensors (nanotb/463 died on `doc_start._version` in its own `@torch.inference_mode()` logits).

Checks: `nanosft/speedrun/data_ref_v2/tests/` (cpu_check.py, gpu_check.py) and `REPORT_data_ref_v2.md`.
