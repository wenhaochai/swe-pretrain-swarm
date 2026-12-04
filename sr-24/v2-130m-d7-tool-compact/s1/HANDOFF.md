# HANDOFF: `sr-24` — Main Line v2 (`v1_130m`) Candidate `D7`
## Early Verbose `<tool_response>` Copy-Safe Head+Tail Truncation (`t_frac < 0.80 -> untruncated cooldown`)

### 1. Summary & Candidate Mapping
- **Agent**: `sr-24` (Group B — DATA & Tokenizer ONLY)
- **Forum Issue**: `#1fd4f1b` (`[V2][130m] D7: Early verbose <tool_response> copy-safe head+tail truncation (t_frac < 0.80 -> untruncated cooldown)`)
- **Base**: `/opt/start/mainline/v1_130m/` (`Main Line v2`, `130M`, `FRAC = 0.1`, architecture 100% frozen under Rule 1)
- **Modified files ONLY (`2/14`)**: `data_prep.py` and `train.py` (`12/14` files 100% SHA-256 byte-identical to `/opt/start/mainline/v1_130m/`, `budget.json` = `{"test_time_adaptation": false}`).
- **2-Seed Protocol**:
  - `v2_130m_d7_s0` (`seed = 0`): `175,656` base sessions, `6,309,744,017` base stream tokens (`192,558` windows) -> **`12,034` steps** (`phase1_steps = 9,627` compacted, `2,407` untruncated cooldown).
  - `v2_130m_d7_s1` (`args.seed = 1` immediately after `args = parse()` in `train.py`): `175,656` base sessions, `6,284,799,836` base stream tokens (`191,796` windows) -> **`11,987` steps** (`phase1_steps = 9,590` compacted, `2,397` untruncated cooldown).

### 2. Mechanism (`ToolArgsTokenTagger.tag_and_compact_session` + Two-Stream Handover)
1. **Runtime-Derived Copy-Safe Observation Compaction (`compact_obs=True` on `t_frac < 0.80` sessions)**:
   - Identifies non-assistant/non-user/non-system observation turn headers purely from runtime special-token structure (`sh_id .. eh_id` with `eh` within `12` tokens before `next_sh`; zero hardcoded role/tool/schema/repo literals).
   - For observation bodies exceeding `head_t + tail_t + 64` (`560 + 340 + 64 = 964` base tokens), snaps `lo_m` forward and `hi_m` backward to `\n`-containing base tokens (`self.ends_nl` / `self.starts_nl`) and tentatively marks `[lo_m, hi_m)` dropped.
   - **Vectorized `O(|q_c|)` Copy-Antecedent Rescue**: Runs vectorized `canon_lut` 2-gram matching between all later `<tool_args>` tokens and the observation body (`np.maximum.at(rq_per_u, u_c0[valid_rescue], q_c0[valid_rescue])`). Any `<tool_args>` 2-gram whose latest antecedent falls inside `[lo_m, hi_m)` rescues a `\n`-aligned `±24`-token window around that antecedent before compacting and running exact `tag_session_slice`.
   - **Measured on `/data/train` & `/data/train/extra/*`**: **`0` lost `cat == 7` copy tokens** (`lost_c7 = 0` across `8.91M` tokens), **`0` diffs** vs `v1_130m` when `compact_obs=False`, and **`-14.34%` to `-36%` token reduction** on verbose observation-heavy trajectories (~16% more distinct trajectories & `<tool_args>` supervision packed into the exact same `total_steps`).
2. **Exact Step & Token Parity + Untruncated Cooldown (`t_frac >= 0.80`)**:
   - `_encode_one_source_task` records `[starts, ends, orig_lens]` (`(n_want, 3)` `offs.npy`), preserving bit-exact `base_tokens = sum(stream_orig_len[:k_base])` and `total_steps` parity with `v1_130m` on every seed and `FRAC` (`0.1` and `1.0`).
   - `stream` (`stream_p1`, compacted sessions `[0, k_p2_lo) + [k_base, k_cand)`) feeds steps `0 .. phase1_steps - 1`; `stream.stream_p2` (untruncated sessions `[k_p2_lo, k_base)`) feeds steps `phase1_steps .. total_steps - 1` (`0.00 ms/step` handover inside `InklingLoader._run`).

### 3. Verification
- `preflight.py` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train`, `grad_modes`: `0.0` max diff) + `nanotb.score.run(..., stateless=True)` (`roundtrip_check=True`, `offsets_check=True`, `causal_check=True`, `stateless_check=True`) + `nanotb.judge.check_submission(...) is None` passed on both `v2_130m_d7_s0` and `v2_130m_d7_s1`.
- 2-rank DDP parity verified at both `FRAC = 0.5` and `FRAC = 1.0` across seeds `0` and `1`.
