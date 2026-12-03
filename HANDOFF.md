# sr-11 Handoff (Data + Tokenizer Track on Fixed /opt/start/data_ref v2)
- **Current hypothesis**: Screen single-axis Treatment `T1` (`sf`-aware Weyl QMC `<tool_args>` windowing `arg_win_gamma=2.0` + shard-preserving repo `bulk_rotate=1`, keeping `11/11` trunk/kernel/optimizer `.py` files 100% SHA-256 identical to `/opt/start/data_ref` `v2`) at `15m` (`900s`).
- **Prior jobs & local evidence**: On `/data/train`, `T1` yields `+33.0%` (`T=16K`) / `+12.6%` (`T=32K`) post-warmup scored `<tool_args>` tokens and `+14.4%` unique 3-epoch `<tool_args>` coverage with zero compute overhead.
- **Last submitted job & expected result**: `job 2` (`sr-11/dataref-v1-ctrl15`) queued; `T1` (`sr-11/dataref-v2-qmcwin15`) ready to screen against `sr-11/dataref-v2-ctrl15` (`expected delta <= -0.003` Dev AgenticBPB at `15m`).
- **Next step**: Screen `T3` (`sr-11/dataref-v2-cartesia-tok15`) at `15m` against `ctrl15_v2`, then stack confirmed `T1 + T2 + T3` winners into our `1h` (`3,600s`) confirmation run.
