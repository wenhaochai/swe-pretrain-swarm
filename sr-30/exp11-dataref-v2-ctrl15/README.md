# `[B][15m-ctrl]` `sr-30/exp11-dataref-v2-ctrl15`

## Controlled Baseline Design (`/opt/start/data_ref/DATA_TRACK.md` v2)

Exact **zero-math-diff 15-minute personal control** of `/opt/start/data_ref` **v2** (`12L x 1024D` single-pass Inkling 2 Mini + exact `1,024`-tap relative-lag bias + `inkling_attn_fused` `SPLIT_FAR=True, BIAS_MODE="hyb"` + `inkling_attnres_v2` + `ShardedInklingMuonH` + `IsoHomoCopyTikTok` `V=32,768` + `/data/train/extra` streaming, `0.14013` @ `1h`) for paired Group B Data screening:

- `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`
- `--target_train_wall`: `790.0` (leaves `~110 s` for post-loop unseen-train SWA/EMA selection, static `1/tau*` temperature folding, `torch.save`, and `nanotb.score`).
- **12/12 non-`train.py` `.py` files are 100% SHA-256 byte-identical** to `/opt/start/data_ref` v2.
- Zero trunk, optimizer, LR, tokenizer, or data-stream math changes relative to `/opt/start/data_ref` v2.
