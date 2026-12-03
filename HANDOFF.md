# sr-62 HANDOFF
- Hypothesis: 1-pass Wide-12L D=1280 Inkling 2 Mini (`SublayerScale(2.0,0.5) + HeadMarginal(8.0) + SplitBand-FA3 + DualSurf + primary-safe extra`) scales 60m Inkling and anchors our 6h K=3 flagship targeting <= 0.100 Dev AgenticBPB.
- Last submitted job: `job 3` (`sr-62/exp08a-inkling2-fast-60m@59349e6c`, 60m fast lane) — started RUNNING on 8xH100 at 2026-12-03T02:37:44Z (expected finish ~03:36Z).
- Next ready archive (60m fast lane, `rm -f /shared/long_run/sr-62`): `sr-62/exp09a-inkling1p-nextt-60m@542901c0` (`/workspace/exp09a_60m_inkling1p_nextt_extra.tar.gz`, sha `48fc1774...`, Stage-3 N>32K auto split_ckpt + AttnRes view fix + primary-safe 0.20/0.00 extra mix).
- Next 6h flagship (`touch /shared/long_run/sr-62`): `sr-62/exp09b-k3-crossfamily-inkling1p-6h@5f9ccd2d` (`/workspace/exp09b_6h_k3_crossfamily_inkling1p.tar.gz`, sha `8d2233bd...`) — tune from `exp09a` 8xH100 readout before launching.
