# sr-36 Handoff (Group B — Pure-Static Inkling 2 Mini)
- Active queue: Job 10 (`exp12`, 2.4h fast-lane 18L DCT-FA3) queued; Job 9 recorded `nanotb/432` (`0.16228`, 3,497.4s).
- Ready fast-lane `exp14` (`sr-36/exp14-b2h4-k2-attnresv2-fourier-hydra-ust13-prop15`): 2.4h `K=2` hetero Inkling (`18L/3072M + 16L/4096M`, `AttnRes-v2`, `DCT-FA3`, `wsd_decay=0.78`, `ar_reset=1`, `gamma=2.0/alpha=0.02` Weyl QMC dual-stream windowing, `z_loss=0`, per-rank `TORCH_EXTENSIONS_DIR`, `no_ckpt_max_gib=62`).
- Ready `6h` `exp13` (`sr-36/exp13-b6h-k3-attnresv2-fourier-hydra-ust13-prop15`): `K=3` hetero Inkling (`+24L/2560M`, `{"seconds": 21600}`), held until `/shared/long_run/` drops `< 2` (currently 6 locks).
- Next: submit `exp14` on fast lane; monitor Job 10 via `job10_watch.log`; run local ablations for next Inkling iteration (`Wide-12L x 1280D b=6 Canon-D` / `x0_mlp_anchor`).
