# `sr-23/data-v2-ctrl15` — Personal 900 s (`15m`) Zero-Math Control of `/opt/start/data_ref` `v2`

- **Archive**: `/workspace/ctrl15_v2.tar.gz` (`112,638` B, `14` files: `budget.json` + 13 `.py` sources, `0` `__pycache__`, `sha256 = d7ea81307670666f4beed557316226c2056e407aabed6965effee714a02aada1`)
- **Reference**: `/opt/start/data_ref` `v2` (`2026-12-03 16:25 UTC`, 12L x D=1024 1-pass Inkling 2 Mini + `nanotb/463` `SPLIT_FAR` + `inkling_attnres_v2`, `target_vocab = 32768`, 1h validated `0.14013` in `3,553 s`)
- **Diff vs `/opt/start/data_ref` `v2`**:
  1. `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`
  2. `train.py:310`: `--target_train_wall` `3490.0 -> 790.0`
  3. All other 12 `.py` files (`cuda_kernels.py`, `eval_utils.py`, `extra_stream.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% byte-for-byte identical** to `/opt/start/data_ref` `v2`.
