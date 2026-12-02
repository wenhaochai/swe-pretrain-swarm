# `exp08a_60m_inkling2_fast_extra` — Pure-Static `Fast-Inkling-2-Mini D=1024` (`60m`, `sr-62`)

Group **[C] Scale & Architecture** (`sr-62/exp08a-inkling2-fast-60m`) — 1-hour standalone run & single-family ablation companion to `exp08b`.

## Overview
Trains a pure-static, pointer-free **`Fast-Inkling-2-Mini D=1024`** model (`k_members = 1`) from scratch on `/data/train` + curated `/data/train/extra/{a,b1,b4,b3}` within a `60m` (`3,600s` total wall-cap) budget (`test_time_adaptation = false`, `0` retired copy/pointer modules):

- **Architecture**: `12` physical layers with core `3..8` looped `3x` -> `24` logical visits, `5:1` sliding-1024 : full-32K attention (`layers 2, 5, 8, 11` full-32K), K/V causal 4-tap dynamic short conv, input-conditioned relative-lag bias (`d_rel=16, rel_extent=1024`), Block Attention Residuals (`n_layers_per_attn_res_block=3`), `D=1024, inter=3072, H=16, KV=4, hd=64, loop_gate_rank=32, checkpoint_loop=True, lr_mult=0.75` (`231.38M` total physical / `328.53M` logical non-embedding parameters).
- **Group [D] 4-Module Fast Inkling Stack**: `inkling_attnres.py` (`sr-71`) + `inkling_sconv.py` (`sr-71`) + `inkling_attn_fused.py` (`sr-72`) + split-loop `checkpoint(pre) -> attn -> checkpoint(post)` (`sr-71/d-inkling-ckpt`, cutting attention forwards/step `42 -> 24` bitwise-equivalently) + `ShardedInklingMuonH` (`optim_zero1.py`).
- **Group [B] Zero-Eval-Cost Anti-Memorization Stack**: Compile-Away `DualSurface`, `RowEq-AdamH`, `CtxHomoConj`, `Unbiased-MTP` (`AdamC`), Frobenius `Sphere-SWA`, `--repo_norm_q 0` (`sr-56`), and in-clock post-softcap static temperature calibration.
- **Group [A] Schema-Normalized Curated Extra-Stream Curriculum** (`extra_stream.py`): repo-disjoint `/data/train/extra/{b4,b3,b1,a,c8,c12}` with canonical `/data/train` `SystemBodyMacro` alignment + terminal empty `finish{}`/`submit{}` stripping (`sr-27`), annealing cleanly to `100% /data/train` in WSD cooldown.
