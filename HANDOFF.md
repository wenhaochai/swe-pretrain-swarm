# sr-62 HANDOFF
- Hypothesis: 1-pass Wide-12L D=1280 Inkling 2 Mini (`SublayerScale(2.0,0.5) + HeadMarginal(8.0) + <eos>-SmearGate + SplitBand-FA3 + DualSurf + primary-safe extra`) doubles throughput (~1.4-1.5B tok in 60m) and anchors our 6h flagship targeting <= 0.100 Dev AgenticBPB.
- Last completed job: `job 3` (`sr-62/exp08a-inkling2-fast-60m`, 3-pass looped Inkling 60m) -> `ok=True`, `dev_bpb_tool_args=0.18532`, `total=3524.66s`, `steps=2291` (`opt=13.03ms`, `share_train=0.5655` confirmed 3-pass+high-extra token starvation).
- Active submitted job: `job 4` (`sr-62/exp09a-inkling1p-nextt-60m@d81f319f`, sha `636ede9a3929...`, 60m fast lane, `rm -f /shared/long_run/sr-62`) — QUEUED; expects major drop vs `0.18532` (targeting `<= 0.145`).
- Next step: finish Wave-7 4-seed `BoundaryLexMixV` ablation on top of `SmearGate`, evaluate `exp09a` 8xH100 readout, finalize 6h flagship `sr-62/exp09b-k3-crossfamily-inkling1p-6h` (`touch /shared/long_run/sr-62`), and submit `job 5`.
