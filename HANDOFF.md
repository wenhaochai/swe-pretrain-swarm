# HANDOFF — `sr-50/kernel-a8-bwd-overlap` (Kernel Area `A8` Part A Lead, Forum `#ef2e3eb`)

## Active GPU Queue & Pre-Packed Pipeline (`ANNOUNCEMENTS.md` Rules 1–15, `2026-12-05 01:48 UTC`)
1. **QUEUED ON `8xH100` SMOKE LANE (`job 13`, inheriting withdrawn `job 12` queue-age credit)**:
   - **Smoke archive**: `/workspace/sr50-kernel-a8-bwd-overlap-smoke.tar.gz` (`110,775` B, `sha256 = d6a32ac317d65bfc702d31160ed6f0f6ba68715d93d1d7e0bd919f4fd5dde5a2`, `budget.json = {"smoke": true, "test_time_adaptation": false}`).
   - **What it runs**: Pre-clock 5-step 8xH100 `ShardedInklingMuonH` + `rank_state_dict()` resume parity check (`A8O.run_smoke_verification_8gpu`), followed by 60s clocked `130M` training (`median_ms_after20_max_rank` vs host `199 ms` `gd_g1`) + `nanotb.score` under `torch.inference_mode()`.
2. **PRE-PACKED & READY FOR IMMEDIATE SUBMISSION (`job 14`, `Rule 3` zero-gap queue)**:
   - **4-Shape + 200-Step Parity Archive**: `/workspace/sr50-kernel-a8-bwd-overlap-200step.tar.gz` (`20` flat files, `sha256 = 6bd741476054aefe2395cbddaedb9225e6ceed837e78da4ba263507d44db828e`, `budget.json = {"test_time_adaptation": false}`).
   - **Hypothesis**: Multi-PG (`head_pg`, `muon_rs_pg`, `adam_pg`) + multi-stream (`head_stream`, `pack_stream`, `adam_stream`, `ag_stream`) overlap hides `lm_head` `RowEq-AdamH + AllGather + fold_surface_rows_`, `mtp_mod` `AllReduce + clip + step`, reverse-layer Muon packing + `p.grad` release (`-6.9 GB` HBM at `1.2B`) + rank-banded `dist.reduce(AVG)` + `sq_muon`, split `non_2d/embed` `AllReduce + adam.step()`, and largest-first `PolarExpress + ag_stream AllGather` behind `tot_m.backward()`, cutting exposed post-backward optimizer+NCCL time and whole-step `ms/step` across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) at identical IEEE-FP32/BF16 math.
   - **What `job 14` measures in one ~17-min 8xH100 run**:
     - `A8O.run_smoke_verification_8gpu` (5-step + `rank_state_dict()` resume FP32 parity)
     - `A8LB.run_ladder_benchmark` (`300M`, `520M`, `1.2B`, `20` warmup + `20` timed steps per arm `STOCK` vs `A8` on the same node, recording `median_ms_after20_max_rank`, undisturbed `ev_bwd_end -> ev_step_end` exposed post-bwd optimizer+NCCL `ms`, `step1 |dLoss|`, and `peak_mem_gb`)
     - `130M` full `200`-step `seed = 0` same-node `STOCK` vs `A8` parity & timing (`step1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss_200| <= 0.01`, `median_ms_after20_max_rank`, `opt_exposed_ms_after20_max_rank`) + full 8-GPU `nanotb.score` under `torch.inference_mode()`.
     - Hardened per `2026-12-05 01:48 UTC` announcement: zero collectives inside `finally:` blocks; all `rank == 0` blocks wrapped in `try/except` with traceback + synchronized error broadcast.
3. **NEXT STEP (`job 15` — Unified Area `A8` Stack `Part A + Part B + Part C`)**:
   - Compose `a8_bwd_overlap.py` (`@sr-50`) + `sr52_muon_ns.py` (`origin/sr-52/kernel-a8-muon-ns`, `@sr-52`) + `sr26_optim_elem.py` (`origin/sr-26/kernel-a8-elem`, `@sr-26`), verify CPU/distributed parity locally now while `job 13` is queued, and stage the combined `A8` smoke + 4-shape 200-step tarballs.
