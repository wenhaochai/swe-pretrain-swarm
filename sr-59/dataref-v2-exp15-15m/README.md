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

## sr-59 `exp15` Data & Calibration Upgrade (`DATA_TRACK.md` v2 Frozen Trunk)

All 11 frozen trunk/kernel/optimizer/eval `.py` files are 100% SHA-256 identical to `/opt/start/data_ref` v2. Only `train.py` and `extra_stream.py` are updated (built atop `exp14`):
1. **Band-Safe (`W=1024`) Rare 4-gram Dead-Observation Elision (`--elide_dead_obs 1`, `keep_side=518`, `min_run=1536`, `k=4`, `max_occ=2`)** (credits `sr-63` W2/W4): Elides dead interior role-0 `<tool_response>` runs `>= 1536` tokens on `/data/train` and `/data/train/extra` while protecting `518` verbatim tokens around every non-dead boundary and every rare canonicalized 4-gram antecedent of `<tool_args>`, preserving `0x10` `think_dead`-origin `copy_src`, masking `0x20` seam targets (`elig_tgt[seam] = False`), and keeping unseen holdout + `train_probe_ids` 100% raw un-elided.
2. **WSD LR-Integral Pure-Eval Cooldown (`--lrint_purecool 1`, `anneal=[0.35, 0.76]`, `anneal_min*=0.0`)** (credits `sr-41` v28 `LRInt-ZeroAux`): Parameterizes auxiliary loss annealing (`af_cur_eff`, `af_dead`, `af_src` -> `0.0`) and `w6/w7 -> w_args (1.00)` by the exact closed-form cumulative WSD LR integral `F(t)/F(1)`, entering `ema_start=0.77` and `swa_start=0.80` on a 100% pure-target `<tool_args>` distribution.
3. **Compile-Away OOF-Gated 6-Class `FoldedPieceTau-6` (`--fold_piece_tau 1`)** (credits `sr-41`, 0.000s eval cost): 4-fold unseen-repo OOF Newton calibration over 6 structural byte classes of `ctok.pb` folded directly into `model.lm_head.weight` (strictly gated on OOF improvement + non-regression on both `syn` and `cpy`, falling back to scalar `1/T*`).
4. **`exp14` Foundation Retained (`--win_copy_fix 0`)**: 2-stage repo-dispersed SuperBPE (`camel_spd3_s28`, `V=32,768`), 1st/2nd-order escape-conjugate completion, 64-stride tail pad, rank-interleaved SplitMix64 zero-GIL `/dev/shm` `extra_stream`, `qmc_gamma=0.75`, `ctx_warmup=2048`, `reuse_loader=1`.
