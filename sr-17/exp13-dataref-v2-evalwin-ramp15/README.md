# `[B][15m]` `sr-17/exp13-dataref-v2-evalwin-ramp15`

## Paired 15-Minute Group-B Eval-Aligned Windowing + Smooth Warmup Ramp Screen (`target_train_wall=790.0`)

Single-axis Group-B windowing/loss-ramp experiment layered on `sr-17/exp12-dataref-v2-mmap-extra15` (`job=2` staged) over frozen `/opt/start/data_ref` v2 (`12L x 1024D`, `I=3072`, `H=16`, `KV=4`, `head_dim=64`, `loop_num_passes=1`, `full_attn_offset=3`; `12/12` trunk/kernel/optimizer files SHA256-identical).

### Exact Changes vs `sr-17/exp12-dataref-v2-mmap-extra15` (`0` Extra GPU FLOPs, `0` Extra H2D Bytes)
1. **Eval-Aligned `BOS` Prepending on Cropped Continuation Windows (`L_sub = T - 1, S_sub = L_sub // 2`)**:
   - `nanotb/bpb.py` evaluates every sliding window (`pos > 0`) with `ids[0] == BOS`, whereas `data_ref` v2 trained cropped `L > T` continuation windows (`55%` of `/data/train` tokens) without `BOS` at `pos_ids == 0`—starving `RoPE(0)` / `InklingStaticSConv` / `10/12` `SWA=1024` attention sinks on continuation windows.
   - Prepends `ctok.bos_id` at `idx 0` on every cropped window (`w > 0`) across both `/data/train` (`pack_epoch_sharded_bins`) and `/data/train/extra/` (`extra_stream.py`).
2. **Smooth Linear Loss-Weight Ramp Over `[ctx_hard_warmup=128, ctx_warmup=2048)` (`ctx_ramp_min=0.25`, `uint8` `0..255`)**:
   - Replaces hard `8,192`-token zero-masking on cropped windows (`25%` of every `32K` continuation window discarded!) with `128` hard warmup tokens (`SConv` kernel + initial sink stabilization) followed by a smooth `0.25 -> 1.00` linear loss-weight ramp over `[128, 2048)` (`2x` local `SWA=1024` receptive field), transported in the existing 1-byte `uint8` `val` slot (`0` extra H2D bytes).
3. **`<tool_args>`-Proportional Weyl-QMC Window Selection (`win_qmc_pow=1.25`, `win_qmc_eps=0.05`)**:
   - Replaces uniform window selection on `> 32K` sessions (where Window 0 often holds only prompt + initial exploration reads while edit/patch `<tool_args>` synthesis lives in tail windows) with `O(1)` shared `args_blk128.i64` prefix-sum queries (`(2 * cat6 + cat7) ** 1.25 + 0.05 * mean_mass`), preserving multi-epoch coverage via per-session Weyl-QMC.
4. **Eval-Aligned Internal SWA/EMA & `temp_cal` Window Probe (`_select_eval_doc_windows`, `0.00s` Extra Wall)**:
   - Aligns internal unseen-repo `val_probe_docs` (`2` windows/doc max) with `BOS`-prepended `(w = 0, w_best_args >= 1)` windows so SWA/EMA arm selection and folded `1/T` calibration optimize the exact `nanotb/bpb.py` multi-window distribution.

### Local 3-Seed CRN Ablation on Unseen `/data/train` Repos (`0` `/data/dev` Reads)
| Arm | `mean_bpb_args` | `delta` (`wins`) | `mean_bpb_synth` | `delta` |
|---|---:|---:|---:|---:|
| `0_v2_ctrl` (`data_ref` v2) | `15.7834` | `+0.0000` | `16.6083` | `+0.0000` |
| `1_bos_only` (`+BOS`, `ctx_warmup=8192`) | `15.8857` | `+0.1022` (`1/3`) | `16.1508` | `-0.4575` |
| `2_bos_ramp` (`+BOS` + `[128, 2048)` ramp) | `15.3264` | `-0.4571` (`3/3`) | `15.5695` | `-1.0388` |
| `3_bos_ramp_qmc1` (`+Weyl-QMC pow=1.0`) | `14.6819` | `-1.1015` (`3/3`) | `14.9291` | `-1.6792` |
| `4_bos_ramp_qmc_pow15` (`+Weyl-QMC pow=1.5`) | `14.5679` | `-1.2156` (`3/3`) | `14.7604` | `-1.8480` |
