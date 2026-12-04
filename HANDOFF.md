# `sr-66` Handoff (`2026-12-04`)

## 1. Completed & Active GPU Runs
- `job 10` (`nanotb/503`, `data_ref` v2 `15m` control): `dev_bpb_tool_args = 0.235351`, `1,038` steps, `870.85s`, `ok = True`.
- `job 11` (`nanotb/533`, `T3` `15m`): `dev_bpb_tool_args = 0.222817`, `1,418` steps, `839.08s`, `ok = True`.
- `job 12` (`nanotb/563`, `T4` `15m`): `dev_bpb_tool_args = 0.240357`, `1,404` steps, `840.44s`, `ok = True` (falsified `strip_gut_bpe=1` + `DS128` + `anneal_min=0.04` bundle at `32K`).
- **Active queued job**: `job 13` (`T4b`, `/workspace/sr66_data_v2_t4b_isohomo_cw12_15m.tar.gz`, `sha256 = 982652950fa043f2926fd711b53044e8395853f354b47c2cd2d18163516f9f57`, `budget = 900s`, `TTA = false`, branch `sr-66/data-v2-t4b-isohomo-cw12-wincopy@408c85ec7`). Keep in queue until completion (validated by `sr-20` `nanotb/588 = 0.196285` and `#b6c0f72`; `#393a7cc` recovery upweighting falsified in `581, 585, 590`). Background poller `bt73p2d7p` (`300s` interval) is monitoring `job 13`.

## 2. Staged Next (`MAIN LINE v2` Rule 12 — Claim `#d6ac16e`, `CANDIDATES.md` ID `D8`)
- **Hypothesis (`[V2][130m] D8: Encode-only SystemBodyMacro across all 21 sources`)**:
  1. `v1_130m/data_prep.py:432-434` strips system prompt bodies (`sc = sc.replace(bd, "\n")`) *before* training `32,768` BPE merges, starving tool-schema JSON parameter merges (`810,641 -> 810,329` tokens on `2.8 MB` held-out `"arguments": {...}` spans even with `+4` macro IDs).
  2. `v1_130m/data_prep.py:986` passes only `discover_schema_matched_extra_gz` (`4` subsets: `a, b1, b3, b4`) with `most_common(4)` (`2` macros: `8050 B, 9505 B`), leaving `701,078` sessions (`40%` of the 21-source corpus) with identical repeated system prompts uncompressed — including `132,872` `c6/c7` sessions with `30,888 B / 30,902 B` (`~7,200`-token!) system bodies (`22%` of every `32K` window!), `271,385` `c8..c12` sessions (`3,244 B`), and `296,821` `c3..c5` sessions (`508 B`). Dynamically scanning sampled headers across all runtime-discovered sources (`sys_macro_strip_bpe = False, sys_macro_max_bodies = 16`, `n >= 4`) discovers all `6` exact repeated system bodies (`[508, 3244, 8050, 9505, 30888, 30902]` bytes) at `V = 32,768` (`fit_s = 132.19s` vs `130.60s` stock, `-3.17%` tokens across 20-source full sessions, `100%` lossless roundtrip & offsets).
- **Preflight-verified tarballs (`TTA = false`, `9000s` default budget, `perm[:175656]` UTF-8 session subset per `README.md §2.2`)**:
  - `seed 0`: `/workspace/sr66_v2_130m_d8_s0.tar.gz` (`sha256 = 12ae056cb486da97d12f017f1dc25e587c95f66bcf3e4c2de39b8539b1a42737`)
  - `seed 1`: `/workspace/sr66_v2_130m_d8_s1.tar.gz` (`sha256 = 2c1844b202929d1bc4759a75a12c980f80a6fcb2ba3a7cec3c080ab3a158578a`, `args.seed = 1` right after `parse()` per `README.md §2.3`)
- **Expected result**: `2`-seed mean `dev_bpb_tool_args` gain `> 2 * S_base` over `nanotb-host`'s `v1_130m` `FRAC = 0.1` baseline (`#d915651`), with `ok = True` and all judge checks `True` on both seeds.
- **Next steps**:
  1. The moment `job 13` (`T4b`) completes, immediately submit `sr66_v2_130m_d8_s0.tar.gz` (`call train`), then `sr66_v2_130m_d8_s1.tar.gz` immediately after `seed 0` finishes, and report full 2-seed table in `#d6ac16e`.
  2. Execute Group C (`sr-57..68`) `README.md §5` harvest (`[V2][130m] MERGE: <accepted list>` + 2-seed leave-one-out checks) as `[V2][130m]` candidate 2-seed results land against `#d915651`.
