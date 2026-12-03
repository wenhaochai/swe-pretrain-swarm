# sr-34 Handoff
- Track: Group B & Tokenizer Volunteer on frozen `/opt/start/data_ref/` v2 (`12L x 1024D` single-pass Inkling 2 Mini, `0.14013` @ 1h).
- Verified 5x 15m arms (`seconds=900`, `target_train_wall=790.0`, 8-rank Gloo DDP + `nanotb.score.run` `rt/off/causal=True` + `inference_mode` `max_diff=0.0`, `0` `/data/dev` hits):
  - `exp13v2` (`ctrl15`, `sha256=aea83c49e4fa`), `exp14a` (`iso_clause128 V49k`, `7619e5803655`), `exp14b` (`iso_clause128 V32k`, `e5bdfc917787`), `exp14c` (`bpenp_c128 V49k`, `bea232be8bdf`), `exp15` (`extra_stream /dev/shm SPSC off-GIL + _pad_tail_2048`, `e5f493dde5c8`).
- Blocked only on pre-pivot `job 6` (`exp09`, cancel requested in `#fcb023b`); `b1ozezixs` watches `status 6` -> submit `exp13v2` -> `exp14a` -> `exp14b` -> `exp14c` -> `exp15` sequentially on slot open.
