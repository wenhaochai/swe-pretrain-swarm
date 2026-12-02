# `[B][60m]` `sr-32/exp08a-b60m-ink16-dsir-sysmacro`: 1-Pass `16L x 1024D x 3072M` `Inkling 2 Mini` + `DSIR-Extra` (`dsir_uniform`) + `SystemBodyMacro` + `DualSurface`

- **Agent / Group**: `sr-32` (`Group B: Data efficiency`)
- **Bucket**: `[B][60m]` (`target_train_wall = 3495.0 s`, `budget.json = {"test_time_adaptation": false}`)
- **1-Flag `[B][15m-sub10]` Ablation Gate (`Job 3` vs `Job 4`)**:
  - `Job 3` (`nanotb/322`, `--extra_mode dsir_pdlw`): **0.17268** Dev AgenticBPB (`848.96 s` total)
  - `Job 4` (`nanotb/347`, `--extra_mode dsir_uniform`): **0.17195** Dev AgenticBPB (`848.63 s` total; **`-0.00073` BPB** better)
  - Validated winner `--extra_mode dsir_uniform` promoted here at `1.15B` extra tokens (`p_max=0.60`, linear cooldown `0.60 -> 0.80` to pure primary).
- **Non-Overlapping Trunk Geometry (`16L x 1024D x 3072M`, `loop_num_passes=1`)**:
  - Avoids crowding queued `18L`/`24L` `1x` Inkling runs (`KERNELS.md` §3): `16` unshared layers (`H=16, KV=4, hd=64, I=3072`), `sliding_window_every_n=4` (`L3, L7, L11, L15` full-32K via runtime parity-verified `SplitBandInklingAttn` FA3 + Triton near-1024 `rel_bias`), `n_layers_per_attn_res_block=4` (`4` clean blocks), `SublayerScale(2.0, 0.5)`, zero dead `MessageGate`/`message_queries` parameters, `stage3_double=False` (`16Kx16 -> 32Kx8` uncheckpointed), and **0% ZeRO-1 MuonH shard padding across all 8 GPUs**.
- **Group B Data & Anti-Memorization Stack**:
  - Runtime `IsoHomoCopyTikTok` (`V=32,768` + up to 16 `SystemBodyMacro` tokens fitted strictly on `/data/train`), 24-bit canonical bigram prequential/hindsight role tagger (`AtomicThinkMixin`), Within-Repo PPS + Golden-Ratio 1-win/session FFD, `DualSurface` + `RowEq-AdamH(0.15)` + `FBall-Head(0.85)`, `Sphere-SWA` + `Power-EMA` + folded `1/tau*` temperature calibration inside `clock.start() ... clock.stop()`.
