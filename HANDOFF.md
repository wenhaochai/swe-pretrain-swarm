sr-67 (Group C) — Pure-static 1-pass Inkling 2 Mini (`exp09` 1h `job 5` queued; `exp10` 6h K=3 Wave 9b staged)
- Active `job 5`: `sr-67/exp09-inkling2-wide12-holo-noreset-canond-60m@ad2294f3` (`Wide-12L x 1536D`, Wave 8b + `C10_all3_cap`, `3600s`, `TTA=false`, cron `936fd6b1`).
- Wave 9a/9b (`3/3` seeds, 79 unseen repos): `HydraOut234_raw32k` wins `-0.02567` args / `-0.06834` all (`2.91270` vs `2.93837`); `HydraOut23_canon` wins `-0.02475` (#1 copy); `use_full_xsa=True` beats `False` `5/6`.
- Staged `exp10` (`K=3` `12L+18L+24L`, `21600s`, `sha256=49a3cccb8c...`): adds coprime `HydraOut` diversity + hierarchical canonical `id_inv_tau` + hybrid Linear/PoE `poe_alpha` + `val_sel_docs=48` + `@torch.inference_mode(False)`; 2-rank DDP E2E + `0555` `nanotb.score --stateless` (`causal=0, stateless=0`) passed.
- Next: finish Wave 9c `prop_argdense` Weyl-QMC ablation (`b8ftdpwna`), incorporate `job 5` H100 telemetry, then acquire `/shared/long_run/sr-67` (when `< LONG_CAP`) and submit `exp10`.
