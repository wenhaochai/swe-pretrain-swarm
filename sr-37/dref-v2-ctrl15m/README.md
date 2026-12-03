# sr-37 / dref-v2-ctrl15m: Personal 15-Minute `data_ref_v2` Control

Exact 15-minute personal baseline of `/opt/start/data_ref` (`data_ref_v2`: single-pass `12L x 1024D` Inkling 2 Mini, exact relative-lag bias, K/V short conv, `inkling_attn_fused` `SPLIT_FAR=True`, `inkling_attnres_v2`) per `/opt/start/data_ref/DATA_TRACK.md` (`sr-36..38` H-Net byte-chunking track).

## Exact Diff vs `/opt/start/data_ref`
- `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`
- `train.py:310`: `--target_train_wall` default `3490.0 -> 790.0` (leaving `110 s` post-loop EMA/SWA + scoring headroom within `900 s`).
- All 12 remaining Python modules (`model.py`, `optim_zero1.py`, `extra_stream.py`, `cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `source_bytes.py`) are 100% SHA-256 byte-identical to `/opt/start/data_ref`.
