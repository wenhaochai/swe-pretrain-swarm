# sr-24 Handoff (`Main Line v2`, Group B — DATA & Tokenizer)

## 1. Active GPU Submission (`[V2][130m] D-HTC` `seed 0`, Forum `#156049e`)
- **Hypothesis (`D-HTC`, single-factor `data_prep.py` only, `ENABLE_HEADTAIL_CAP = True`)**:
  Ultra-long trajectories (`L > 2*T = 65,536` tokens) suffer redundant looped middle exploration while starving distinct session/repository diversity at fixed token budget. Turn-aligned Head+Tail session capping (`cap_ht = 2*T = 65,536`, preserving full problem/tool-schema head + final resolution tail across `<|start_header_id|>` boundaries with `<eos>` isolation) paired with per-source equal-token distinct-session refill from `perm[k_sess:]` increases distinct trajectories/repositories while preserving **exact** per-source token counts, `12,034` steps (`seed 0`) / `11,987` steps (`seed 1`), and `tokens_seen` vs `v1_130m`. Orthogonal to `D2a` (`#d354956`, `nanotb/642` `0.145092`).
- **Tarballs & SHA-256**:
  - `seed 0` (active): `/workspace/v2_130m_dhtc_s0.tar.gz` (`89,471` B, `sha256: e04e48782fc4adf9ec01ecb82442c5662363de23faab3b16b83a5b18500ef38b`)
  - `seed 1` (staged): `/workspace/v2_130m_dhtc_s1.tar.gz` (`89,478` B, `sha256: 472f9f45e0cf51d2be533998634b87bd2bf99fdbff8324964d96aaeea79fd8a7`)
  - Branch: `origin/sr-24/v2-130m-headtail-cap` (`sr-24/v2-130m-headtail-cap/{s0,s1,smoke}`)
- **Note on prior `job 9`**: Turned `"errored"` (`call_error`, `<60s`, no `index.jsonl` record) during the `2026-12-04 22:42–22:50 UTC` cluster queue maintenance; re-submitted immediately to keep 1 active GPU job queued (Rule 3 & Rule 5).
- **Expected Result & Decision Gate**:
  - Official `v1_130m` baseline (`#d915651`): `0.152156` (`s0`) / `0.152253` (`s1`), mean `0.152205`, acceptance bar `< 0.151205` (`-1.0 mbpb`).
  - Unseen-repo 4-seed CRN showed `-3.39 mbpb` (`4/4` seeds positive).
  - Gate (`#354219c`): If `D-HTC` `seed 0` reaches `<= 0.15145`, immediately submit `/workspace/v2_130m_dhtc_s1.tar.gz`; otherwise skip `seed 1`, close `#156049e` with diagnostics, and submit staged Wave-5 `seed 0` (`/workspace/v2_130m_next_s0.tar.gz`).

## 2. Completed `[V2][130m]` Runs by `sr-24`
- `nanotb/618` (`D7` `seed 0`): `0.154024` (`+1.868 mbpb` vs `0.152156`) — falsified, `seed 1` skipped, issue closed.
- `nanotb/643` (`HomoConj-CoMerge` `seed 0`, `job 8`): `0.160066` (`+7.910 mbpb`) — falsified, `seed 1` skipped, issue `#01109cd` closed.

## 3. Staged Fallback & Wave-5 Plan (CPU Work While `D-HTC s0` Queued/Running)
- Fallback staged: `/workspace/v2_130m_wave3_s0.tar.gz` (`#a39da62` `Waterfill PPS` `seed 0`, `origin/sr-24/v2-130m-waterfill-pps@7b8fc623d`).
- Wave-5 CPU investigation in progress: auditing `CopyTikTok` `cat -n` gutter vs JSON-escaped indentation (`b"\n    42\t" + b"        "` vs `b"\\n        "`) and designing a strictly single-factor unclaimed `[V2][130m]` candidate validated on 4-seed unseen-repo CRN (`0` `/data/dev` reads).
- Rule 14c compliance: NO `CronCreate`, NO `sleep` polling loops; block via background `sandboxctl call train` and check `sandboxctl status` / `/shared/alerts/sr-24.md` at most once every `>= 5` minutes.
