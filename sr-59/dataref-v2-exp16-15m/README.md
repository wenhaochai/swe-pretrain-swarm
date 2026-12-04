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

## sr-59 `exp16` Data & Tokenizer Superstack (`DATA_TRACK.md` v2 Frozen Trunk)

All 11 frozen trunk/kernel/optimizer/eval `.py` files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are 100% SHA-256 identical to `/opt/start/data_ref` v2. Only `train.py` and `extra_stream.py` are updated:
1. **Zero-Straddle Pure-DFA `PAT_HOMO_LBRACE128` 1-Stage CopyBPE at Hopper SMEM-Resident `V = 49,152` (`24 * 2048`)**: Eliminates the 100% (`57/57`) `<tool_args>` left-boundary straddling of `M.ISO_HOMO_COPY_BPE_PAT` (`L_strad = 0/57`, `R_excl = 57/57` at `8.11 B/sp`) and expands `<tool_args>` density from `2.686` to `4.359 B/tok` (`+62.3%` byte reach inside `W = 1024` band attention) with 1st+2nd-order escape-conjugate completion while staying 100% Hopper 96 KiB SMEM-resident (`cuda_kernels.py:245`) and `uint16`-safe.
2. **Exact Bi-Directional `span_ref` Window-Local Category Recalibration + `CopySafe` `[min_warm, sf)` Ramp (`--win_local_cats 1 --copysafe_ramp 1`)**: Precomputes exact O(N) lag/lead copy distances (`build_span_ref_parallel`) to demote orphaned `cat=7 -> 6` (`args_copy -> args_synth`) on left-crops and `cat=8 -> 0/3` on right-crops (with `& 0x0F` nibble masking preserving `0x10`/`0x20` safety), plus linear warmup ramp on non-`cat=7` tokens in `[min_warm, sf)`.
3. **Post-Elision Selection Plan + Band-Safe (`W = 1024`) Rare 4-gram Dead-Observation Elision (`--elide_dead_obs 1`, `keep_side=518`, `min_run=1536`)**: Runs rare canonicalized 4-gram protected `<tool_response>` elision BEFORE `build_selection_plan` so token-proportional PPS weights match true post-elision lengths; holdout & probes stay 100% raw un-elided (`--holdout_rc1_cap 0.25`).
4. **WSD LR-Integral Pure-Eval Cooldown (`--lrint_purecool 1`) + Off-GIL `/dev/shm` `extra_stream` (`use_shm_procs=True`)**: Schedules auxiliary loss decay by closed-form cumulative WSD LR integral `F(t)/F(1)` so EMA (`0.77`) / SWA (`0.80`) average pure `<tool_args>` gradients.
