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

## sr-59 `exp14` Data-Only Upgrade (`DATA_TRACK.md` v2 Frozen Trunk)

All 11 frozen trunk/kernel/optimizer/eval `.py` files are 100% SHA-256 identical to `/opt/start/data_ref` v2. Only `train.py` and `extra_stream.py` are updated (built atop `exp12a` + `exp13`):
1. **Rust 2-Stage Repo-Dispersed SuperBPE (`--tok_mode camel_spd3_s28`, `V=32,768`)**: Stage-1 CamelCase+3-digit BPE (`80%` of `n_core`) + Stage-2 bounded cross-word SuperBPE (`SUPERBPE_PAT2_S28`, `20%` of `n_core`, `df >= 3` repos, per-chunk cap `<=8` doc / `<=12` tool-call×3, `<=24` UTF-8 bytes) + 1-copy `system_bodies` + 1st/2nd-order JSON escape-conjugate completion (`+4.3%` unseen-repo tool-args `bpt`, `-0.01765` unseen-repo `bpb_tool_args` across 2 seeds).
2. **64-Stride Tail Padding + Bin-Cost Alignment**: `_PAD_STRIDE = 64` in `extra_stream.py` and `_pad_tail_2048` + `pad_64_area` in `train.py` (16x shorter dummy KV span than 1024-stride).
3. **Rank-Interleaved SplitMix64 Stratified `should_use_extra`**: Eliminates both global and per-rank extra-mix binomial burstiness across 8 GPUs.
