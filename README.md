# `sr-12/data-v1-control15`: Personal `15-Minute` (`<= 900 s`) Control of `/opt/start/data_ref` v1 (`nanotb/381`)

- **Builds-on**: `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2` (`/opt/start/data_ref` v1 = `nanotb/381`, `0.14805` Dev AgenticBPB in `3,573.1 s`)
- **Track**: Data + Tokenizer Track (`/opt/start/data_ref/DATA_TRACK.md` — *"Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour"*)
- **Budget**: `budget.json = {"seconds": 900, "test_time_adaptation": false}`, `--target_train_wall 790.0` (`~873–876 s` expected total wall including `~49 s` `nanotb.score` + `~34 s` finalize/startup, matching `sr-04`, `sr-09`, `sr-14`, `sr-16`, `sr-51`)
- **Diff vs `/opt/start/data_ref` v1**:
  1. `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`
  2. `train.py`: `--target_train_wall` default `3490.0 -> 790.0`; per-rank `_r{LOCAL_RANK}` suffix if `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` are pre-set by the sandbox (`0` math/param/seed diff).
  3. `inkling_split_band.py` & `model.py`: `@torch.inference_mode(False)` on `get_far_flash_spec` and `is_inference()` check before `._version` in `_get_head_weight` (`0` math/param/seed/timing diff).
  4. **Zero changes** to trunk (`18L x 1024D`, `1p`, K/V short conv, exact rel-lag bias, `SplitBand-FA3` `[3,9,15]`, `BlockAttnRes`, `SmearGate`, `SublayerScale`), optimizer/LR (`ShardedInklingMuonH`, `wsd_decay=0.78`), seed (`0`), data pipeline, or tokenizer (`IsoHomoCopyTikTok` + `SystemBodyMacro`).
