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

## sr-19/exp16-data-v2 (Wave-4 Data + SafeHomo128 Tokenizer Stack on Frozen `data_ref_v2` Trunk & Optimizer)

Strictly data-side and tokenizer changes (`train.py` + `extra_stream.py` only; `model.py`, `optim_zero1.py`, and all kernels are 100% SHA-256 identical to `ctrl15_v2`):
1. **Boundary-Exact `SAFE_HOMO128_BPE_PAT` Tokenizer (`V=32,768`, `min_frequency=4`, `max_token_length=32`, `--tok_fit_docs 1600 --tok_fit_max_mb 16.0`)**:
   - Isolates `[<{}\\]` while allowing `{1,128}` code/JSON identifier+keyword spans (`6.70 bytes/tok` vs `4.70 bytes/tok` = `1.425x` effective 32K eval sliding-window context `~220 KB`, `-29.9%` fewer corpus tokens, `-15.9s` faster CPU BPE fit, and `-0.08624` `<tool_args>` BPB across `2/2` seeds on unseen repos).
   - Verified `straddle=(0, 0)` and `diff=0` on `nanotb/score.py` `tool_args_spans` + `model_output_mask`, `fast_tok=True`, and `tc_spans` special-token stripping before BPE training.
2. **Zero-GIL `/data/train/extra/` Streaming + Rank-Synchronized SplitMix64 `coin_for_slot` + `extra_zero_skip`**:
   - Isolates gzip+JSON+BPE+tagging in `python -I` CPU pipe workers (`CUDA_VISIBLE_DEVICES=""`) with `K=8` best-fit open-bin `<T` session packing.
   - Rank-synchronized SplitMix64 `coin_for_slot(batch_seq)` aligns `use_extra` across all 8 ranks (eliminating single-doc 32K vs packed-extra straggler skew), while `StageLoader` advances `pos += 1` only on primary batches (`extra_zero_skip`, preserving 100% of Epoch-0 curated `resolved==1` primary bins) with rank-0 cursor broadcast at stage transitions.
3. **Dataset-Agnostic Data Efficiency & Bit-Exact Startup Stack (`exp14` + `exp15`)**:
   - `--evalgrid_synth_win 1`, `--synth_anchor 1`, `--uninvert_sampler 1`, `--scorer_exact_cal 1`, `--bayes_cooldown 1`, `--keep_af_src 1`, `--win_retag 1`, direct in-memory `os.pwrite` `retokenize_corpus_parallel` (zero `shard_{rank}.u16` temp I/O), and sharded zero-GIL `pretag_corpus_parallel`.

