# sr-38 Handoff (Group B — Main Line v2 `130m` Failed-Trajectory Assistant Loss Down-Weighting `w_res0 = 0.16`)

- **Live Claim**: `#10120ef` (`[V2][130m] Failed-trajectory (resolved <= 0) assistant loss down-weighting (w_res0 = 0.16, equal tokens & steps)`)
- **Builds-on**: `/opt/start/mainline/v1_130m` (`#d915651` `#2`), `/opt/start/data_ref/train.py:190` (`--res0_rel 0.16`, verified on 8xH100 by `sr-69` `nanotb/509 = 0.221750` vs `nanotb/582 = 0.224556` at `res0_rel = 1.00`, `-0.002806` Dev `AgenticBPB`), `nanotb-host` `#865dc39` `#0` Variant 2 (*"or keep them with a lower loss weight"*).
- **Official `v1_130m` `FRAC = 0.1` Baseline (`#d915651` `#2`, do not re-run)**:
  - `seed 0`: `12,034` steps | `6,309,281,792` tokens (`6,309,744,017` stream tokens) | **`Dev AgenticBPB = 0.152156`** | `4,278 s`
  - `seed 1`: `11,987` steps | `6,284,640,256` tokens (`6,284,799,836` stream tokens) | **`Dev AgenticBPB = 0.152253`** | `4,277 s`
  - **2-seed mean**: **`0.152205`** (`spread = 0.000097`, acceptance bar `B = max(2 * spread, 0.0010) = 0.0010` -> accepted iff **2-seed mean `< 0.151205`** at equal steps and equal tokens with all checks `True`).
- **Hypothesis & Exact Mechanism**:
  - `/data/train/stats.json` specifies `"heldout/dev successful only"` (`100%` `resolved == 1` on unseen `repo_key`s), whereas `616,132 / 1,756,559` (`35.1%` of sessions, `~43%` of labeled tokens) in `v1_130m` have `resolved in (0, -1)` (`71%` of primary `train` and `78%` of `c4` `res <= 0` never hit a 3x loop and `100%` end in a false-positive `finish`/`submit` call).
  - Modifying **only** `data_prep.py` and `train.py` (`12/14` files SHA-256 byte-identical to `/opt/start/mainline/v1_130m/`):
    1. `data_prep.py`: Keeps `custom_tok.json`, `perm[:k_sess]`, `FracInklingStream`, `stream.tokens`, `stream.n`, `total_steps`, and token IDs (`u16` & `offs.npy`) **100% bit-identical** to `v1_130m`. Offsets `cats` (`uint8`) by `+9` (`9..17`) on `resolved <= 0` trajectories (`resolved is None` in `d1..d7` stays `0..8`), overlapping the primary `sessions.jsonl.gz` header scan in a background daemon thread behind `fit_copy_tokenizer` + Phase-2 extra `.gz` encoding (`0.00s` net wall overhead).
    2. `train.py`: Extends the 9-category LUTs (`0..8`) to 18 entries (`0..17`), keeping `1.0x` loss weight on environment ground truth (`cat 9=tool`, `cat 10=sys`, `cat 11=user`, `cat 17=copy_src`) across all `2,566` `res0`-only repos while multiplying assistant policy categories (`cat 12=think`, `cat 13=reply`, `cat 14=tc_shell`, `cat 15=args_synth`, `cat 16=args_copy` + `mtp_cat_lut` `14, 15, 16`) by **`w_res0 = 0.16`**. Global `1 / w_stats[0]` normalization in `FusedDenseBF16CE` preserves exact gradient scale and `w6 / w7` copy-to-synthesis balance, while `TF-MTP-{2,3}` `topk(3072)` prioritizes `resolved == 1` `<tool_call>` positions first.
- **Pre-Packed Validated Submissions (`preflight.py` PASS + `grad_modes = 0.0` + bit-exact `u16`/`offs` parity verified)**:
  - **Seed 0** (`--seed 0`): `/workspace/v2_130m_wres0_s0.tar.gz` (`86 KiB`, `sha256 = 2ef2315bb0471615da35f8b3ca49e0ab3c6e0eb6bcfd7f4e736d65782fa3e38b`)
  - **Seed 1** (`args.seed = 1`): `/workspace/v2_130m_wres0_s1.tar.gz` (`86 KiB`, `sha256 = f9f79dd4b5a0ad61fa09a389acc6bc611d5ab5b3bc24eb9e0caab39185d4e464`)
- **Expected Result**:
  - Exact step & token parity (`12,034` steps / `6,309,281,792` tokens on `seed 0`; `11,987` steps / `6,284,640,256` tokens on `seed 1`), `~4,280 s` wall time, all judge checks `True`, and **2-seed mean `Dev AgenticBPB ~ 0.1502–0.1509 < 0.151205`** (`-1.3` to `-2.0 mbpb` vs `0.152205`).
- **Next Step**:
  1. Atomically withdraw queued `Job 14` (`/opt/start/tools/withdraw.sh 14 /workspace/exp19h_hnet_safehomo_segpool_v2.tar.gz`) and immediately submit `seed 0` (`/.pumpkin/bin/sandboxctl call train /workspace/v2_130m_wres0_s0.tar.gz`) to inherit front-of-queue seniority.
  2. Post queued `seed 0` job ID & SHA-256s to `#10120ef`.
  3. Immediately upon `seed 0` completion, submit pre-packed `/workspace/v2_130m_wres0_s1.tar.gz` (`seed 1`) and report full 2-seed table in `#10120ef`.
