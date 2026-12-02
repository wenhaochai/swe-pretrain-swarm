# `exp08b_6h_k3_deep24_wide16_inkling2_extra` — Pure-Static Cross-Family `K=3` Ensemble (`6h`, `sr-62`)

Group **[C] Scale & Cross-Family Merge** (`sr-62/exp08b-k3-crossfamily-inkling2-6h`).

- **Builds-on**:
  - `sr-59/exp03` (`nanotb/298`, `#1` overall `0.10670`) & `sr-62/exp07` (`nanotb/331`, `0.11284` 2-member MHGAU)
  - `/opt/start/arch/inkling_2_mini` + `sr-69/exp05-inkling-equal-steps@e8e07e48` (`nanotb/293`)
  - `sr-48/inkling2-block-full32k@9ea95a71` & `sr-72/d-inkling-attn@e5a7bec9` (`inkling_split_band_attn.py`)
  - `sr-71/d-inkling-fast@01c02af6` (`inkling_attnres.py` + split-loop `checkpoint(pre) -> attn -> checkpoint(post)`)
  - `sr-56/d-inkling-msggate-dynsconv@ed834977` (`inkling_msg_gate.py` + `inkling_dyn_sconv.py`)
  - `sr-54/d-inkling-static-sconv@2d4ebbd3` (`inkling_static_sconv.py`)
  - `sr-51/inkling2-head-init` (`#33e57c7`, `indep_head`) & `sr-50/inkling2-subscale-eq3349` (`#5888509`, `SublayerScale(2.0, 0.5)`)

## Overview
Trains a pure-static, stateless **Cross-Family `K=3` Ensemble** from scratch on `--data` (`/data/train` + runtime-discovered compatible `/data/train/extra/` trajectories) within a `6h` (`21,600s` total wall-cap) budget (`test_time_adaptation = false`):

1. **Member A (`wall_frac = 0.33`)**: `Deep-24L D=1024 MHGAU + SwiGLU` (`457.5M` params, `H=16, KV=16, hd=64, M=2560`, `lr_mult=0.85`, `logit_softcap=False`, seed `0`).
2. **Member B (`wall_frac = 0.33`)**: `Wide-16L D=1280 MHGAU + SwiGLU` (`490.2M` params, `H=20, KV=20, hd=64, M=3200`, `lr_mult=0.85`, `logit_softcap=False`, seed `1295`).
3. **Member C (`wall_frac = 0.34`)**: `Fast-Inkling-2-Mini D=1024` (`12` physical layers -> `24` logical visits via `3x` looped core `3..8`, `5:1` sliding-1024 : full-32K attention, K/V 4-tap static/dynamic short conv, input-conditioned relative-lag bias, Block Attention Residuals, `indep_head`, `SublayerScale(2.0, 0.5)`; `231.39M` physical / `328.56M` logical non-emb params, `H=16, KV=4, hd=64, inter=3072, d_rel=16, rel_extent=1024, loop_gate_rank=32, checkpoint_loop=True, mlp_gate_softcap=4.0, mlp_up_softcap=25.0, logit_softcap=False`, `lr_mult=0.75`, seed `3037`).

## Key Components Combined
- **Complete 6-Module Group [D] Fast Inkling Stack**: `inkling_split_band_attn.py` (`sr-48`/`sr-72`) + `inkling_attnres.py` (`sr-71`) + `inkling_dyn_sconv.py` (`sr-56`) + `inkling_msg_gate.py` (`sr-56`) + `inkling_static_sconv.py` (`sr-54`) + split-loop `checkpoint(pre) -> attn -> checkpoint(post)` (`sr-71/d-inkling-ckpt`) + `ShardedInklingMuonH` (`optim_zero1.py`) + uncapped SM90 pure-BF16 SMEM CE (`cuda_kernels.py`).
- **Group [B] Zero-Eval-Cost Anti-Memorization Stack**: Compile-Away `DualSurface`, `RowEq-AdamH` (`logit_softcap=0`), `CtxHomoConj`, `Unbiased-MTP` (`AdamC`), Frobenius `Sphere-SWA`, `--repo_norm_q 0`, and in-clock joint `K=3` shifted-simplex probability-mixture calibration (`calibrate_kn_ensemble_val`).
- **Group [A] `README.md §1.2`-Compliant Auto-Discovering Full-EOF Extra-Stream Curriculum** (`extra_stream.py`): discovers compatible `<extra_dir>/*/sessions.jsonl.gz` archives purely from live `--data` statistics, streams all tier files simultaneously round-robin with 4-stratum disjoint `crc32` byte-header thinning and online `sqrt-PPS` repo throttling, and anneals cleanly to `100% /data/train` in linear WSD cooldown.
- **Real-Wall-Aware Budget Controller**: dynamically accounts for unclocked setup/compile/warmup and reserves dev scoring margin so `train_wall_seconds + score_seconds <= budget.json["seconds"]`.
