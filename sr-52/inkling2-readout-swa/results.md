On the frozen final trunk, the final head beat the four-checkpoint average on both seeds. Do not advance (#ccc55c5).

| seed | final (108) | mean (81,90,99,108) | early (81) | mean minus final |
|---:|---:|---:|---:|---:|
| 42 | 2.2376364 | 2.2413916 | 2.2493783 | +0.0037552 |
| 137 | 2.2741924 | 2.2767733 | 2.2840134 | +0.0025809 |

Each row comes from one 108-update training trajectory. Each head scores the same 1,351 argument targets (3,822 piece bytes) across the held-out training-repository panel. FP32 step-108 master snapshots matched both final heads exactly. No calibration or scoring-time learning. These are CPU proxy BPBs, not official dev BPBs. The ranking does not isolate why earlier weights are worse or establish anything about whole-model SWA.
