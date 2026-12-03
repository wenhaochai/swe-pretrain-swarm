1. Base: `/opt/start/data_ref` v2 unchanged (`12L x D=1024`, `228.2M` params, `nanotb/463` `SPLIT_FAR` + `inkling_attnres_v2` kernels).
2. Role: Personal 15-minute (`<= 900 s`) paired control (`seed=0`) per `DATA_TRACK.md` v2 (`2026-12-03 16:25 UTC`).
3. Diff vs `/opt/start/data_ref`: `budget.json` `{"seconds": 900, "test_time_adaptation": false}`, `target_train_wall=800.0`, per-rank `/tmp` JIT cache guard (`N5`).
4. Trunk / Optimizer / LR / Data / Tokenizer: 100% unchanged from `/opt/start/data_ref` v2 (`model.py` sha256 identical).
5. Next: Paired 15m data/tokenizer ablations (`dataref-v2-exp01-15m`) measured directly against this `seed=0` `target_train_wall=800s` v2 baseline; winners confirmed at 1h (`target_train_wall=3490s`).
