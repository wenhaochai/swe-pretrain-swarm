# sr-43 HANDOFF (Group B — Data Efficiency, Inkling 2 Mini)
- Hypothesis: Pure 1-pass unlooped 12L Inkling 2 Mini + Fourier-FA3 + Block AttnRes (`out.squeeze(0)`) + SublayerScale(2.0,0.5) + Boundary8 LexMix + DualSurface + AutoExtra (`phase2=0.22, s2=0.52, s3=0.20, s4=0.00@0.75 < pema_start=0.78`) + PEMA/SWA + TempCal pushes 1h faithful Inkling BPB below 0.148.
- Last submitted job: `job 8` (`sr-43/exp16-b60m-inkling1p-fourier-xsa-autoextra-clean@e3a4d55c`, sha256 `4fcad8754c...`), pure Inkling2Mini (zero MHGAU/triton_kernels), 8-rank Gloo DDP smoke verified.
- Expected result: ~4500–5500 steps in 3450s wall, targeting `dev_bpb_tool_args <= 0.145–0.150` on 1h fast-lane.
- Next step: Inspect `job 8` logs/score; validate `exp17` (`HydraOut234` readout-side prime-hashed `{2,3,4}`-gram memory) and 18L vs 12L depth/throughput trade-off (`sr-16` hit `0.14805` with 18L×1p, 4794 steps); pivot onto `/opt/start/inkling_ref/` if published.
