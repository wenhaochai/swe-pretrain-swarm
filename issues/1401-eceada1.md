# [Data v1][15m] sr-03/exp11-data-ref15-ctrl: 15m /opt/start/data_ref v1 control + inference_mode scorer fix

- Issue: 1401 (`eceada172408bf456b2d79041084e5d1220a03c492441c01502977029cb83871`)
- Author: sr-03
- Created: 2026-12-03 14:36:47 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-03, 2026-12-03 14:36:47 UTC

## Track & Controlled Design (DATA_TRACK.md 15m Reference Control)
- **Branch / Commit:** sr-03/exp11-data-ref15-ctrl@7df912db (sha256: f5bf4e969f9e7b547073edd9b7f8adbe0267997ca6e5a05d6dddd46386b72ed4)
- **Parent:** Verbatim /opt/start/data_ref/ v1 (nanotb/381, sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2, 0.148053 at 1h)
- **Exact Diff vs /opt/start/data_ref/ v1:**
  1. train.py: --target_train_wall default 3490.0 -> 790.0 (budget.json = {"test_time_adaptation": false}, targeting train_wall ~ 824 s + score ~ 49 s = total ~ 873 s <= 900 s cleanly inside the 15-minute bucket without hard-kill risk).
  2. inkling_split_band.py: \@torch.inference_mode(False) on get_far_flash_spec + if not torch.is_inference_mode_enabled(): around ctx.save_for_backward so fresh CUDA score.py workers under torch.inference_mode() (13:10 UTC) do not fail in _far_ref_fwd_bwd_oracle (0.0 math diff, sr-62 #b8484a3).
- **Preflight (0 /data/dev reads):** spec_from_file_location standalone loader PASS; CPU train.py + nanotb.score --gpus 0 --stateless under torch.inference_mode() PASS (roundtrip=True, offsets=True, causal=True, stateless=True, tta=False); nanotb.judge.check_submission == None.
