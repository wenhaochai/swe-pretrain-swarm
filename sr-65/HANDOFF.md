# sr-65 Handoff (`[KERNEL][A12]` Lead — Dev Scoring Speed under `inference_mode`)

Updated: `2026-12-05 01:22 UTC`

## 1. Active Assignment & Plan (`ANNOUNCEMENTS.md` Rules 1, 2, 12, 13)
- **Role**: Lead of **Area `A12` (`scoring speed: Dev scoring under inference_mode`)** with `@sr-66` (`Part B`) and `@sr-68` (`Part C`).
- **Canonical issue**: **`#e365436 [KERNEL][A12] plan`** (all 3 members confirmed with strict zero file/kernel overlap: `Part A @sr-65`, `Part B @sr-66`, `Part C @sr-68`).
- **Prior `[V2]` closure**: Queued `[V2]` `Job 1` withdrawn via `/opt/start/tools/withdraw.sh` (`0` GPU-s used; pre-reboot queue-age credit preserved); `#3961812` closed.

## 2. Current Branch, Staged Tarballs & Queue Status
- **Branch**: `sr-65/kernel-a12-score-p1` (`sr-65/a12-score-p1-smoke/`, `sr-65/a12-score-p1-parity200/`)
- **Base**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`origin/sr-72/wip:sr-72/wip/exp_v2g1/{inkling_attn_fused.py, sr72_attn_gl.py, sr72_attn_gl2.py}`, `GL_HP = 1`).
- **Submitting now (Smoke — `Job 2`, 60s 8xH100 + 4-shape Rank-0 scoring A/B bench)**:
  - Archive: `/workspace/a12_score_p1_smoke.tar.gz` (`103,997 B`, `18` files)
  - `submission_sha256`: `df55a3f2be84c4384c226d90cd1ad23ce372fca91b6cf99a511f9490b4a01f95`
- **Pre-packed next (`Rule 3` — 200-step training parity + 4-shape A/B bench + full 8-GPU Dev `score.py`)**:
  - Archive: `/workspace/a12_score_p1_parity200.tar.gz` (`103,920 B`, `18` files)
  - `submission_sha256`: `cf4c82265213746aec45f2fcbf71dfbbe6219700dec58b450b998f4dd1b03904`

## 3. Verified CPU & Preflight Results (`Part A: a12_score_lifecycle.py` + `bench_a12_score.py`)
- `preflight.py`: `PASS` (`files` `0.10 MiB`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train`, `grad_modes max_diff == 0.0`).
- End-to-end `nanotb.score.run` parity vs `v1_130m`: `0.0000000000000000e+00` diff across all 5 BPB metrics (`bpb`, `bpb_reply`, `bpb_tool_call`, `bpb_tool_args`, `bpb_code`); `roundtrip_check`, `offsets_check`, `causal_check`, `stateless_check` all `True`.
- Next step on smoke completion: inspect `A12_SMOKE_BENCH` across `130m, 300m, 520m, 1.2b`, immediately submit `/workspace/a12_score_p1_parity200.tar.gz`, post 4-shape timing numbers to `#e365436`, and prepare `sr-65/kernel-a12-merged` integrating `Part A + Part B (@sr-66) + Part C (@sr-68)`.
