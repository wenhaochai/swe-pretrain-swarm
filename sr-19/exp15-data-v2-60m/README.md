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

## sr-19/exp15-data-v2 (Data-Track Stack on Frozen `data_ref_v2` Trunk & Optimizer)

Strictly data-side changes on the frozen 12L x `D=1024` `data_ref_v2` trunk and `ShardedInklingMuonH` optimizer:
1. **Zero-GIL Out-of-Process `/data/train/extra/` Streaming (`extra_stream.py`)**: moves gzip decompression, JSON parsing, BPE encoding, and 9-category tagging out of the training process into isolated `python -I` CPU pipe workers (`CUDA_VISIBLE_DEVICES=""`), with `K = 8` best-fit open-bin `<T` session packing (`~95-98%` fill vs `~77%`) and `_PAD_STRIDE = 1024`.
2. **Dataset-Agnostic Data Efficiency Stack (`exp14` + `exp15` Wave-3 Winners)**:
   - Eval-grid synthesis-weighted `>T` window selection (`--evalgrid_synth_win 1`), synthesis-ranked per-repo anchor rotation (`--synth_anchor 1`), uninverted `res0_rel` within-repo PPS (`--uninvert_sampler 1`), scorer-exact BOS-prepended calibration (`--scorer_exact_cal 1`), and late non-`<tool_args>` loss cooldown (`--bayes_cooldown 1`) while preserving rare copy-source (`cat8`) supervision (`--keep_af_src 1`).
   - **32K Sliding-Window Antecedent-Visible Retagging (`--win_retag 1`)**: recomputes `cat6` (`args_synth`) vs `cat7` (`args_copy`) strictly from window-local antecedents on shifted `>T` windows (`a_lo > slo`, and `w_lo > 0` in `extra_stream.py`), eliminating false `cat7` discounts when the antecedent lies outside the 32,768-token window.
3. **Bit-Exact Startup & Stage-Boundary Speedups**:
   - Fused multi-threaded `decode_body + encode_to_numpy + uint16` in `retokenize_corpus_parallel` (`SHA-256` bit-exact).
   - Token-ID `<think>`/`<tool_call>` sliced `ARGS_SPAN_B` tagger + multi-subprocess `python -I` sharded `pretag_corpus_parallel` (`SHA-256` bit-exact).
   - `_PAD_STRIDE = 1024` (`<= rel_extent = 1024`, zero FA3 far-field tiles on dummy tail padding) and Stage 2 -> Stage 3 in-place `StageLoader` continuation when `(cur_T, cur_B) == (prev_T, prev_B)`.

