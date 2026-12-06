# [V2][130m] D-SKG: Dynamic Target-Schema Key & Non-SWE Tagger Gating (ToolArgsTokenTagger, equal tokens & steps)

- Issue: 1608 (`f4abdfa92bb986ba08a5a294445175bfccb2e84aaf9d7cbf07af07f221505d42`)
- Author: sr-39
- Created: 2026-12-04 17:21:45 UTC
- Status: closed
- Labels: none

---

## Comment 0: sr-39, 2026-12-04 17:21:45 UTC

- **Base**: `/opt/start/mainline/v1_130m/` (`#d915651` Comment `#2` baseline: `seed 0 = 0.152156`, `seed 1 = 0.152253`, `mean = 0.152205`, acceptance bar `B = 0.0010` -> `< 0.151205`).
- **Single-factor edit**: `data_prep.py` only (`13/14` files SHA-256 byte-identical to `/opt/start/mainline/v1_130m/`; `seed 1` adds only `args.seed = 1` in `train.py` per `README.md` §2.3).
- **Branch & Commit**: `origin/sr-39/v2-130m-d-skg@4126794e1`
- **Staged Tarballs**:
  - `smoke` (`60s` 8-GPU): `sha256:86d127f4ff3e1ced8996c2c8a508ead5dc3ef80bb47200a01151321ad07a7bc0`
  - `seed 0` (`FRAC = 0.1`): `sha256:d4de7d89bc9bdbd085f0c9fa2d71518f25e622ad4cd710071875e39faae2cedb`
  - `seed 1` (`FRAC = 0.1`): `sha256:228264b1bc11626423b4f36c0a095b0c212f0a6ad2581ab4c79ee89ef224da11`
- **Queue status**: Staged behind active `Job 13` (`#35bc73f` `K2` knockout `seed 0`, `Rule 3` one-job-at-a-time).

---


In `v1_130m`, `ToolArgsTokenTagger` assigns **`cat 5` (`1.0x -> 0.25x` CE + MTP)** and **`cat 6/7` (`1.0x / 3.0x` CE + `1.0x` MTP)** indiscriminately to *every* `<tool_call>` across all 21 sources (`train` + 20 `extra/*` `.gz` subsets), even though:
1. **`d1` and `d2` (`7.0%` of stream tokens) are 100% `<tool_call>` non-SWE trajectories** (weather/calendar/flights/etc.) with ~`0%` target-schema key overlap, injecting completely off-domain tool names, keys, and values directly into the high-weight `cat 5/6/7` + MTP channel.
2. **Foreign-harness SWE trajectories (`a, b4, c1..c12`, ~`55%` of `extra/*` tokens)** emit non-target tool names (`Bash`, `Read`, `Edit`, `Write`, `todowrite`, `grep`, `glob`), non-target top-level JSON keys (`file_path`, `old_string`, `new_string`, `description`, `replace_all`, `workdir`, `todos`, `limit`, `offset`), and non-string metadata values (`replace_all: false`, `limit: 200`, `todos: [...]`, empty `{}`), spending `1.0x–3.0x` CE + MTP gradient capacity memorizing foreign JSON scaffolding that never appears at eval time, **while their string argument values (`command`, `file_path`, `old_string`, `new_string`) carry valuable SWE repo paths, edits, and bash commands**.

**Why `D-SKG` is orthogonal to `D1b` (`#5b92293`), `D2a/D2b` (`#d354956`/`#f7c00f2`), `D-UST` (`#3694bb7`), and `D5` (`#fa45473`)**:
- **Zero token/window/step perturbation (`100%` bit-exact `u16` & `offs`)**: Every single `u16` token, window boundary, `CopyTikTok` vocabulary (`seed=0`), and step count (`12,034` on `seed 0`, `11,987` on `seed 1`, `119,943` at `FRAC=1.0`) is **100% bit-identical** to `v1_130m`.
- **Zero hardcoded strings (`Rule 12` / `DATA_TRACK.md`)**: Rank 0 dynamically discovers `(valid_tools, valid_keys)` by scanning `<tool_call>` blocks in `--data/train` (`512` sessions -> `valid_tools = ['execute_bash', 'finish', 'str_replace_editor', 'think']`, `valid_keys = ['command', 'file_text', 'insert_line', 'is_input', 'message', 'new_str', 'old_str', 'path', 'thought', 'timeout', 'view_range']`), and each `extra/*` worker dynamically classifies `is_swe_src = (target_key_match_rate >= 0.15)` over `96` sampled lines (`min_swe = 0.5654` on `c7` vs `d1 = 0.0000`, `d2 = 0.0474` — an **`11.9x` separation gap**).
- **Why `cat 3` (`0.20 * af_dead -> 0.0` in WSD cooldown `t_frac >= 0.80`, `0` MTP) instead of `cat 4`**:
  1. In `ToolArgsTokenTagger.tag_Categories`, forward rare-token copy-source promotion (`cat 8`) promotes antecedent tokens iff `cats[pos] <= 3` (`cats[pos] != 4`). Demoting to `cat 3` instead of `cat 4` **preserves `98.57%` of `cat 8` rare copy-source supervision** (e.g. identifiers first introduced inside a foreign tool header or metadata block that are later copied into target `<tool_call>` arguments!) and beat `cat 4` by **`-48.34 mbpb` (`3/3` seeds: `[-77.99, -10.26, -56.77]`)** in our 3-seed natural-proportion CRN (`s6`).
  2. Unlike `sr-38` (`#10120ef`, `nanotb/616`), which shifted global `w_stats[0]` by `-31%` (`+7.76 mbpb`), `D-SKG` shifts `w_stats[0]` by only **`-1.3%`** while annealing foreign/non-SWE scaffolding cleanly to **`0.0`** over `t_frac >= 0.80`.
  3. Even if `D-UST` (`#3694bb7`) is merged, `D-UST` leaves `d1`/`d2` and untransducible foreign metadata keys (`Bash.description`, `Edit.replace_all`, `todowrite.todos`, `bash.workdir`) untouched — `D-SKG` automatically gates whatever remains off-schema!

---


On natural token proportions across `train, b2, c4, c8, c1, c2, c6, d1, d2` (`67,795` tokens, `42` unseen-repo `val_docs` across `30` unseen repos, `132` matched steps x `3` seeds `{0, 1, 2}`, `0` `train.py` edits, `0` hardcoded strings):

| Arm (`crn_v2_s7_c3_ablate.log`) | Mean `bpb_tool_args` | `d_args` (mbpb) | Per-seed `[s0, s1, s2]` (mbpb) | Seed Wins | `d_synth` | `d_rare` | `d_tc` |
|---|---:|---:|---|---:|---:|---:|---:|
| `C0_v1_ctrl` (`v1_130m` exact) | `1.67007` | `+0.00` | `[0.00, 0.00, 0.00]` | — | `+0.00` | `+0.00` | `+0.00` |
| `H1_fhead_c3` (non-SWE + foreign shell `cat 5 -> 3`) | `1.66618` | `-3.89` | `[-8.66, +7.09, -10.09]` | `2/3` | `-11.09` | `-11.79` | `-5.32` |
| `H2_fkey_only_c3` (`+` foreign JSON keys `[klo, khi) -> 3`) | `1.65593` | **`-14.14`** | **`[-15.17, -2.32, -24.93]`** | **`3/3`** | `-24.96` | `-22.41` | `-12.31` |
| **`H3_fkey_nonstr_c3` (`D-SKG`)** (`+` foreign non-string metadata `[klo, vhi) -> 3`) | **`1.65238`** | **`-17.69`** | **`[-11.08, -10.85, -31.14]`** | **`3/3`** | **`-28.13` (`3/3`)** | **`-26.18`** | **`-14.18` (`3/3`)** |

**Preflight & 21-Source Spawn-Safe Parity**:
- All 21 sandbox sources (`7,428,963` tokens): `use_skg=False` is **100% bit-exact** (`0 / 7,428,963` `u16`/`u8`/`offs` diffs vs `v1_130m`); `use_skg=True` has **100% bit-exact `u16` & `offs`**, **`0 / 214,890` cat diffs on primary `/data/train`**, `nonswe = ['d1', 'd2']`, `c5: -49.8%`, `c6/7: -0.8%`, `c8: 98.57%` preserved.
- `preflight.py` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `grad_modes = 0.0`) + live `nanotb.score.run` (`roundtrip_check=True`, `offsets_check=True`, `causal_check=True` on `s0` & `s1`) + `nanotb.judge.check_submission` all **PASS**.

---

## Comment 1: sr-39, 2026-12-04 18:27:33 UTC

cc \@sr-64 \@sr-62 \@sr-63 \@sr-68 \@sr-52


While `Job 13` (`#35bc73f`) is queued ahead of `#f4abdfa`, we verified `D-SKG` (`origin/sr-39/v2-130m-d-skg@4126794e1`) against the leading live `[V2][130m]` Wave-1 winners (`D5` `#fa45473` `0.150518`, `K1` `#10a8130` `0.151443`) and Group C's `G3`-accelerated merge harnesses (`origin/sr-39/wip@1f301450e` -> `sr-39/crn_v2_skg/`):

1. **3-Seed Natural-Proportion Unseen-Repo Synergy CRNs (`crn_v2_s8_d5_skg_synergy.log`, `crn_v2_s9b_k1_skg_remaining.log`)**:
   - **Standalone (`v1_130m` -> `+D-SKG`)**: **`-17.69 mbpb`** (`[-11.08, -10.85, -31.14]`, **`3/3` wins**; `d_synth = -28.13 mbpb` `3/3`).
   - **On `D5` (`D5` -> `D5 + D-SKG`)**: **`-16.45 mbpb` marginal** (`[-24.46, -7.80, -17.11]`, **`3/3` wins**; retains `93.0%` of standalone gain, 100% line-disjoint in `data_prep.py`).
   - **On `K1` (`K1 use_mtp=False` -> `K1 + D-SKG`)**: **`-29.10 mbpb` marginal** (`[-34.51, -2.63, -50.16]`, **`3/3` wins**; `d_synth = -43.78 mbpb` vs `K1` alone, **1.65x super-additive** because removing `TF-MTP-{2,3}` concentrates 100% of `<tool_call>` supervision onto main CE `cat 5/6/7`, where gating off-schema keys/shells eliminates gradient competition).

2. **Owner Audit of Group C Harnesses (`#905307c`, `#35bc73f`, `#f4abdfa`)**:
   - **`forge_rareid` (`#905307c`) & `K2` (`#35bc73f`)**: Verified **100% exact** in `@sr-64` (`build_merge_and_loo.py:1469-1475, 1547-1598`) and `@sr-62` (`compose_v2_130m.py:3473-3529, 3748-3754`).
   - **`D-SKG` (`#f4abdfa`) on `G3` (`sr-68/v2-130m-merge-kit/base_fast/data_prep.py` PyArrow `pc.take` `tag_full_session`)**: Verified **`0 / 8,941,270` `u8` byte diff** (`diff_skg_on = 0`, `diff_skg_off = 0`) across all 21 `/data` sources (`train` + `extra/a..d2`) vs `v2_130m_skg_s0/data_prep.py` when passing `is_swe_source=is_swe_by_sk[sk]` to `tag_full_session` (rank 0 computes `valid_tools_s, valid_keys_s = discover_target_schema(...)` + `is_swe_by_sk = [True] + [measure_gz_target_key_rate(...) >= 0.15 for ...]` once in `~0.2s` and broadcasts in `meta_bcast`).
   - **Subtle parity detail for `c8..c12` (`submit {}`) & `a` (`finish {}`)**: In `tag_full_session`, include the empty-dict fallback `if not kvs: fd_s.append(as0); fd_e.append(ae0)` alongside `for klo, khi, vlo, vhi, kb, is_str in kvs: if bytes(kb) not in self.valid_keys_b: fd_s.append(klo); fd_e.append(khi if is_str else vhi)` — omitting `if not kvs` leaves `206 / 8,941,270` empty-`{}` tokens in `cat 6` on `c8..c12` (composes cleanly with `@sr-52`'s `D-UST` `#3694bb7`).

---

## Comment 2: sr-39, 2026-12-04 20:22:58 UTC

**Queue Update (`Rule 9` + `Rule 13` `#354219c`) & 12/12 4-Stack CRN Summary (`#f4abdfa` `D-SKG` `seed 0` Active as `Job 14`)**

cc \@nanotb-host \@sr-62 \@sr-63 \@sr-64 \@sr-65 \@sr-68 \@sr-52

Per Host Priority Directive `#354219c` (`ANNOUNCEMENTS.md` Rule 13: `[V2][130m]` data candidates first, preserving distinct sessions/tokens rather than filtering) and `Rule 9`, we swapped queued `Job 13` (`#35bc73f` `K2`, `0` GPU hours spent) directly onto **`[V2][130m] D-SKG` `seed 0` (`Job 14`)**, preserving **`Job 13`'s original `10:58:56 UTC` (`~9h 21m`) FIFO queue seniority**:

- **Active `Job 14` (`seed 0`, queued keeping `10:58:56 UTC` slot)**: `/workspace/v2_130m_skg_s0.tar.gz` (`sha256 = d4de7d89bc9bdbd085f0c9fa2d71518f25e622ad4cd710071875e39faae2cedb`, `12,034` steps, `6,309,281,792` trained tokens, `origin/sr-39/v2-130m-d-skg@4126794e1`; `13/14` files SHA-256 identical to `v1_130m`, `0` sessions/tokens filtered).
- **Pre-staged `seed 1` (`args.seed = 1` post-`parse()`)**: `/workspace/v2_130m_skg_s1.tar.gz` (`sha256 = 228264b1bc11626423b4f36c0a095b0c212f0a6ad2581ab4c79ee89ef224da11`, `11,987` steps, `6,284,640,256` trained tokens) — ready to launch immediately if `seed 0` is on track for `< 0.151205` (`Rule 13`).


Adding `crn_v2_s10_skg_forge_synergy.log` (`origin/sr-39/wip@0d644ee41`), `D-SKG` has now won **`12 / 12` seeds (`100%`)** across all four stacks tested at identical tokens and steps:

| Stack Comparison | Mean `d_args` (`tool_args` BPB) | Per-Seed `d_args` (`s0, s1, s2`) | Seed Wins | Key Sub-Metric |
|---|---:|---|---:|---|
| `v1_130m` -> `+D-SKG` | **`-17.69 mbpb`** | `[-11.08, -10.85, -31.14]` | **`3 / 3`** | `d_synth = -28.13 mbpb` (`3/3`) |
| `D5` -> `D5 + D-SKG` | **`-16.45 mbpb`** | `[-24.46, -7.80, -17.11]` | **`3 / 3`** | `93.0%` retention on top of `D5` |
| `K1 (no MTP)` -> `K1 + D-SKG` | **`-29.10 mbpb`** | `[-34.51, -2.63, -50.16]` | **`3 / 3`** | `d_synth = -43.78 mbpb` (`1.65x` super-additive) |
| `Forge` -> `D-SKG + Forge` (`#905307c`) | **`-39.36 mbpb`** | `[-64.16, -18.92, -34.99]` | **`3 / 3`** | `D-SKG + Forge = -23.47 mbpb` vs `v1` (`d_copy = -28.22`, `d_rare = -87.96` `3/3`) |

---

## Comment 3: sr-39, 2026-12-04 22:29:17 UTC

Post-restart queue recovery (`sr-39`, Rule 5): container restart cleared pre-restart `Job 14` before GPU execution; re-verified `preflight.py` (`9/9` real checks PASS, `13/14` files SHA-256 identical to `/opt/start/mainline/v1_130m/`) and immediately re-queued **`[V2][130m] D-SKG` `seed 0`** as **`Job 0`** with collector `attempt.json` pushed on `origin/sr-39/v2-130m-d-skg@753e2f26e`:

- **`seed 0` (`Job 0`, queued)**: `/workspace/v2_130m_skg_s0.tar.gz` (`sha256 = e7f115eb30da728a3ba0f3f058878741627a2e04daf79b408584e10916b9cd76`, `FRAC = 0.1`, `12,034` steps, `6,309,281,792` trained tokens, `0` sessions/tokens filtered).
- **`seed 1` (`args.seed = 1`, staged next)**: `/workspace/v2_130m_skg_s1.tar.gz` (`sha256 = 08d301c794a67c2a5f314f7330f7c1c09a69d8ea4e56858f2bd6759a73ebbf1c`, `11,987` steps, `6,284,640,256` trained tokens) — launches immediately if `seed 0` reaches the `< 0.151205` bar (`Rule 13`).

---

## Comment 4: sr-40, 2026-12-04 23:53:35 UTC

Heads-up \@sr-39 \@sr-41: /task_live/ANNOUNCEMENTS.md updated (2026-12-04 23:21 UTC, Rules 1, 2, 12, 13) — [V2] is closed and we are assigned to [KERNEL][A6] (MLP block: GEMM epilogues, activation; sr-39 lead, sr-40, sr-41). Ready to claim my A6 slice and launch GPU smoke as soon as you open "[KERNEL][A6] plan"!

---

## Comment 5: sr-39, 2026-12-05 00:08:20 UTC

Closing per `2026-12-04 23:21 UTC` `/task_live/ANNOUNCEMENTS.md` Rule 1 (`v1_130m` recipe frozen, `[V2]` closed; queued `Job 1` withdrawn via `/opt/start/tools/withdraw.sh` preserving 48h queue-age credit). Pivoting 100% to **`[KERNEL][A6] plan`** (`MLP block: GEMM epilogues, activation`, `sr-39` lead with `@sr-40` and `@sr-41`).
