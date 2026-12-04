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

## sr-19/exp17-data-v2 (Wave-6b 3/3-Seed Verified Homo2Homo-RD80 + Shifted-BOS + Upper-Nibble Prefix-Ramp on Frozen `data_ref_v2`)

Strictly data-side and tokenizer changes (`train.py` + `extra_stream.py` only; `model.py`, `optim_zero1.py`, `budget.json`, and all 9 kernel/utility files are 100% SHA-256 identical to `ctrl15_v2`):
1. **2-Stage Pure `SAFE_HOMO128 -> RD-SAFE_HOMO128` Repo-Dispersed Tokenizer (`--tok_rd_s1_frac 0.80 --tok_s1_max_len 12`) + Round-Robin `<tool_call>` Span Sampling**:
   - Eliminates `camel_d1` fragmentation completely (both stages use 100% boundary-exact `SAFE_HOMO128_BPE_PAT`, `straddle=(0, 0)` across all `1,499` `<tool_args>` spans). Stage 1 fits `80%` of merges (`max_token_length=12`), and Stage 2 fits `20%` (`6,551/6,551` at `V=32,768`) PUA BPE merges gated by cross-repository document frequency (`min_repo_df >= 4`, `per_repo_cap=2`, `max_bytes=32`) across `~916` unique repos in `22.18 s` (`-0.29 s` faster than 1-stage `exp16`!).
2. **Eval-Isomorphic Shifted-Window `bos_id` Sink (`--shifted_bos 1`) across `StageLoader` + `ExtraWindowStream`**:
   - Places `bos_id` at position `0` of every shifted mid-document window (`a_lo > offs[s_idx, 0]`), matching `nanotb/bpb.py:76` and `_eval_static_val_bpb` / `_fit_and_fold_val_temp` (`-0.00374` solo across `3/3` seeds).
3. **Zero-Overhead Upper-Nibble Mid-Doc Prefix Weight Ramp (`--prefix_ramp 1`) across `StageLoader` + `ExtraWindowStream`**:
   - Replaces hard-zeroing `2,048` (`6.25%`) prefix tokens on shifted windows with hard-zeroing only `warm // 8 = 256` tokens and encoding a 15-level `[0.25 .. 0.95]` ramp in the upper nibble of `uint8` `cats` (`256`-entry GPU LUTs, zero extra H2D bytes or GPU kernels).
   - **3-Seed (`42, 137, 2027`) Unseen-Repo `<tool_args>` BPB (`Wave-6b`, `45,419` exact UTF-8 bytes, `0 /data/dev` reads)**: `exp16_base = 3.32718` -> `shifted_bos = 3.32344 (-0.00374, 3/3)` -> `bos_ramp = 3.32102 (-0.00617, 3/3)` -> `homo2homo_rd80 + bos_ramp = 3.31768 (-0.00950, per_seed=[-0.01419, -0.00653, -0.00778], 3/3 unanimous wins)`.
4. **Inherited `exp14`–`exp16` Data Efficiency, Off-GIL Infrastructure & Post-Warmup Exact Wall-Clock Calibration**:
   - Zero-GIL `python -I` `/data/train/extra/` pipe workers, rank-synchronized SplitMix64 `coin_for_slot`, `extra_zero_skip`, singleton-preserving `pick_unseen_holdout_docs`, `--evalgrid_synth_win 1` (in both `train.py` and `extra_stream.py`), `--synth_anchor 1`, `--uninvert_sampler 1`, `--scorer_exact_cal 1`, `--bayes_cooldown 1`, `--keep_af_src 1`, `--win_retag 1`, `_pad_tail_64`, direct `os.pwrite` retokenization, sharded `pretag_corpus_parallel`, and post-warmup exact real-wall loop budget calibration (`target_train_wall=3500.0`, `post_reserve_s=25.0`, `score_reserve_s=75.0` -> `train_wall_seconds ~ 3489 s`, `total_seconds ~ 3538 s <= 3600.0 s` with `~62 s` safety margin).

