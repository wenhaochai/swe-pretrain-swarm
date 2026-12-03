# sr-22/exp16a-b15m-dataref-v2-ctrl15

15-minute (`900 s`) clean baseline of official `/opt/start/data_ref` **v2** (`ANNOUNCEMENTS.md:465-471`, `DATA_TRACK.md`) for Group B data experiments (`#a6bfd64`):
- **Frozen trunk**: `0` diff on `model.py`, `lexical.py`, `optim_zero1.py`, `cuda_kernels.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `eval_utils.py`, `source_bytes.py`, `extra_stream.py` vs `/opt/start/data_ref/`.
- **Budget**: `budget.json` `{"seconds": 900, "test_time_adaptation": false}` with `--target_train_wall 790.0` (exact 110s post-loop/save reserve matching v2's `3490 / 3600`), plus per-rank `/tmp` cache isolation (`TMPDIR` + `tempfile.tempdir`, N5) and parent-dir `--data` support (N3).
