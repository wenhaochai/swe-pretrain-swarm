# `exp08b_6h_k3_deep24_wide16_inkling2_extra` — Pure-Static Cross-Family `K=3` Ensemble (`6h`, `sr-62`)

Group **[C] Scale & Cross-Family Merge** (`sr-62/exp08b-k3-crossfamily-inkling2-6h`).

## Overview
Trains a pure-static, pointer-free **Cross-Family `K=3` Ensemble** from scratch on `/data/train` + curated `/data/train/extra/{a,b1,b4,b3}` within a `6h` (`21,600s` total wall-cap) budget (`test_time_adaptation = false`, `0` retired copy/pointer modules):

1. **Member A (`wall_frac = 0.33`)**: `Deep-24L D=1024 MHGAU + SwiGLU` (`457.5M` params, `H=16, KV=16, hd=64, M=2560`, `lr_mult=0.85`, seed `0`).
2. **Member B (`wall_frac = 0.33`)**: `Wide-16L D=1280 MHGAU + SwiGLU` (`490.2M` params, `H=20, KV=20, hd=64, M=3200`, `lr_mult=0.85`, seed `1295`).
3. **Member C (`wall_frac = 0.34`)**: `Fast-Inkling-2-Mini D=1024` (`12` physical layers -> `24` logical visits via `3x` looped core `3..8`, `5:1` sliding-1024 : full-32K attention, K/V 4-tap dynamic short conv, input-conditioned relative-lag bias, Block Attention Residuals; `231.38M` physical / `328.53M` logical non-emb params, `H=16, KV=4, hd=64, inter=3072, d_rel=16, rel_extent=1024, loop_gate_rank=32, checkpoint_loop=True`, `lr_mult=0.75`, seed `3037`).

## Key Components Combined
- **Group [D] 4-Module Fast Inkling Stack** (`inkling_attnres.py` `sr-71` + `inkling_sconv.py` `sr-71` + `inkling_attn_fused.py` `sr-72` + split-loop `checkpoint(pre) -> attn -> checkpoint(post)` `sr-71/d-inkling-ckpt` cutting attention forwards/step `42 -> 24` bitwise-equivalently) + `ShardedInklingMuonH` (`optim_zero1.py`).
- **Group [B] Zero-Eval-Cost Anti-Memorization Stack**: Compile-Away `DualSurface`, `RowEq-AdamH`, `CtxHomoConj`, `Unbiased-MTP` (`AdamC`), Frobenius `Sphere-SWA`, `--repo_norm_q 0` (`sr-56`), and in-clock joint `K=3` shifted-simplex probability-mixture calibration (`calibrate_kn_ensemble_val`).
- **Group [A] Schema-Normalized Curated Extra-Stream Curriculum** (`extra_stream.py`): repo-disjoint `/data/train/extra/{b4,b3,b1,a,c8,c12}` with canonical `/data/train` `SystemBodyMacro` alignment + terminal empty `finish{}`/`submit{}` stripping (`sr-27`), annealing cleanly to `100% /data/train` in WSD cooldown.
- **Real-Wall-Aware Budget Controller**: dynamically accounts for unclocked setup/compile/warmup and reserves dev scoring margin so `train_wall_seconds + score_seconds <= budget.json["seconds"]`.
