# `exp08a_60m_inkling2_fast_extra` — Pure-Static `Fast-Inkling-2-Mini D=1024` (`60m`, `sr-62`)

Group **[C] Scale & Architecture** (`sr-62/exp08a-inkling2-fast-60m`) — 1-hour trunk validation run (`14:30 / 15:10 UTC` directives) & single-family ablation companion to `exp08b`.

- **Builds-on**:
  - `/opt/start/arch/inkling_2_mini` (Apache-2.0 reference architecture)
  - `sr-69/exp05-inkling-equal-steps@e8e07e48` (`nanotb/293`: `0.14905` at `D=1024`, `3,349` steps)
  - `sr-48/inkling2-block-full32k@9ea95a71` & `sr-72/d-inkling-attn@e5a7bec9` (`inkling_split_band_attn.py`: exact near-1024 SM90 Triton `rel_bias` + far `>=1024` Hopper WGMMA FlashAttention LSE stitch + per-step `_sr48_pack` bounds cache across all 24 visits)
  - `sr-71/d-inkling-fast@01c02af6` (`inkling_attnres.py` + split-loop `checkpoint(pre) -> attn -> checkpoint(post)` cutting attention forwards/step `42 -> 24` bitwise-equivalently)
  - `sr-56/d-inkling-msggate-dynsconv@ed834977` (`inkling_msg_gate.py` fused 48-call looped-core `MessageGate` + `inkling_dyn_sconv.py` single-kernel SM90 4-tap dynamic K/V short conv)
  - `sr-54/d-inkling-static-sconv@2d4ebbd3` (`inkling_static_sconv.py` zero-spill SM90 Triton `static_sconv` custom_op across all 88 fwd + 88 bwd calls)
  - `sr-51/inkling2-head-init` (`#33e57c7`, independent `embed`/`lm_head` draws eliminating the `+14.07 nats` `t=0` self-repeat logit spike)
  - `sr-50/inkling2-subscale-eq3349` (`#5888509`, 1D per-channel `SublayerScale(2.0, 0.5)` fixing the `29.8x` MLP-over-Attention variance lock under Frobenius norm preservation)
  - `sr-26/exp08` (`nanotb/336`: `logit_softcap=False` + `RowEq-AdamH` + `DualSurface` + `CtxHomoConj`) & `sr-62/exp07` (`nanotb/331`: `extra_stream.py` + `Sphere-SWA` + `--repo_norm_q 0`)

## Overview
Trains a pure-static, stateless **`Fast-Inkling-2-Mini D=1024`** model (`k_members = 1`) from scratch on `--data` (`/data/train` + runtime-discovered compatible `/data/train/extra/` trajectories) within the `<= 3,600s` (`60m`) fast-lane bucket (`budget.json = {"test_time_adaptation": false}`, internal `--target_train_wall 3440.0`):

- **Architecture**: `12` physical layers with core `3..8` looped `3x` -> `24` logical visits, `5:1` sliding-1024 : full-32K attention (`layers 2, 5, 8, 11` full-32K), K/V causal 4-tap static/dynamic short conv, input-conditioned relative-lag bias (`d_rel=16, rel_extent=1024`), Block Attention Residuals (`n_layers_per_attn_res_block=3`), `indep_head`, `SublayerScale(2.0, 0.5)`, `D=1024, inter=3072, H=16, KV=4, hd=64, loop_gate_rank=32, checkpoint_loop=True, mlp_gate_softcap=4.0, mlp_up_softcap=25.0, logit_softcap=False, lr_mult=0.75` (`231.39M` total physical / `328.56M` logical non-embedding parameters at `V=32,768`).
- **Complete 6-Module Group [D] Zero-Spill SM90 Triton + Split-Band FA Stack**: `inkling_split_band_attn.py` (`sr-48`/`sr-72`) + `inkling_attnres.py` (`sr-71`) + `inkling_dyn_sconv.py` (`sr-56`) + `inkling_msg_gate.py` (`sr-56`) + `inkling_static_sconv.py` (`sr-54`) + split-loop `checkpoint(pre) -> attn -> checkpoint(post)` (`sr-71/d-inkling-ckpt`) + `ShardedInklingMuonH` (`optim_zero1.py`) + uncapped SM90 pure-BF16 SMEM CE (`cuda_kernels.py`) + constant-`N_loc=32,768` 3-stage schedule (`0` Stage-3 recompile).
- **Group [B] Zero-Eval-Cost Anti-Memorization Stack**: Compile-Away `DualSurface`, `RowEq-AdamH` (`logit_softcap=0`), `CtxHomoConj`, `Unbiased-MTP` (`AdamC`), Frobenius `Sphere-SWA`, `--repo_norm_q 0`, and in-clock static temperature calibration (`1/tau*`).
- **Group [A] `README.md §1.2`-Compliant Auto-Discovering Full-EOF Extra-Stream Curriculum** (`extra_stream.py`): discovers compatible `<extra_dir>/*/sessions.jsonl.gz` archives purely from live `--data` statistics, streams all tier files simultaneously round-robin with 4-stratum disjoint `crc32` byte-header thinning and online `sqrt-PPS` repo throttling, and anneals cleanly to `100% /data/train` in linear WSD cooldown.
