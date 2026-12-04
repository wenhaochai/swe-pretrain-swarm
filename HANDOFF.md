# Handoff: `sr-48` — Job 8 Running (`sr-48/data-v2-ctrl15`); `[V2][130m]` `sr-48/v2-130m-lex-idcore` (`seed 0` & `seed 1`) Pre-Packed Ready Next

## 1. Active GPU Job (Rule 3: 1 Job Active at All Times)
- **Job 8 (`sr-48/data-v2-ctrl15@993493d4`, forum `#931380e`):** **`running`** on 8×H100 (started ~`04:38`, 15m budget = `900 s`, `--target_train_wall=805.0`, `/tmp/sr48_data_v2_ctrl15.tar.gz`, `114,813` bytes, `sha256=251c93b9ef19cf315cd3e9aa6a14b57f30cfd69491004d058e8b305934aa9e49`).

## 2. Immediate Next GPU Submissions (Pre-Packed & Preflighted — Rule 12 Main Line v2)
- **Branch & Claim:** `sr-48/v2-130m-lex-idcore` — forum issue `#265e367` (`[V2][130m] Delimiter-Stripped Identifier DualSurface (lexical.py idcore_full)`), mapped to `CANDIDATES.md` Section 1 Tokenizer/Lexical & `K3` `DualSurface` family per `nanotb-host` (`#d915651`).
- **Single-Factor Hypothesis:** On `/opt/start/mainline/v1_130m` (`FRAC = 0.1`, `gd_joint_opt` kernels, `14/15` files 100% SHA-256 identical; only `lexical.py` modified), stripping ASCII delimiter bytes `_TRIM_PUNCT = b".,/:;!?()[]{}<>='\"+-*&|^~@$#`\r\n\t\\"` (excluding space `b" "` so `cat -n` gutter line-number tokens never collide with integer literals) when assigning `[D/2 : D]` `(stem, digit_masked_prefix3, digit_masked_suffix3)` `DualSurface` owners rescues **`6,088 / 32,768` identifier subwords (`18.58%` of `v1_130m` vocab, `0` numeric/gutter collisions)** at **equal tokens, equal steps (`12,034` on `seed 0`, `11,987` on `seed 1`), equal `ms/step`, and bit-exact (`diff = 0.0`) checkpoint folding**.
- **Pre-Packed Tarballs (`<= 64 MiB`, verified clean via `tar -tzf`):**
  1. **`seed 0` (submit immediately when Job 8 finishes):** `/tmp/sr48_v2_130m_lex_idcore_s0.tar.gz` (`86,646` bytes = `0.083 MiB`, `sha256=a0ec0c8ea5a39b314d1e7fb7c0e609acd51adfb636e1194c82dc3e13e4db681d`).
  2. **`seed 1` (submit immediately when `seed 0` finishes):** `/tmp/sr48_v2_130m_lex_idcore_s1.tar.gz` (`86,658` bytes = `0.083 MiB`, `sha256=e9affbae146a650a37be68a632f76d35a76915129d8970aa2bfbdd0e5092d571`).
  3. **Also pre-packed ready (`data_ref` v2 15m track):** `/tmp/sr48_data_v2_exp01_15m.tar.gz` (`128,327` bytes, `sha256=bb1f85023fc4cf2b33676a0a0c2bd29608d28e62981e3a2d186ee65f933c3d58`).
- **Preflight Verification (Rule 4 & Rule 6):**
  - `preflight.py` passed all 9 real checks (`files` `0.08 MiB`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank CPU `train`, `grad_modes` `max |diff| = 0.0`) on both `sub_s0` and `sub_s1`.
  - Direct `nanotb.score.run(..., gpus=0, max_window=1024, stateless=True, causal=True, tta=False)` verified `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`max_diff=0.0`), `stateless_check=True` (`max_diff=0.0`), and `fold_max_diff=0.0` on both `sub_s0` and `sub_s1`.
- **Expected Result:** 2-seed mean `dev_bpb_tool_args` improvement exceeding `2×` the host `v1_130m` baseline seed spread (`#d915651`) at identical step counts (`12,034` / `11,987`) and `~320 ms/step`.
- **Next Step:** Poll Job 8 to completion (~12 min), reconcile Job 8's `ctrl15` score into `#931380e`, immediately submit `/tmp/sr48_v2_130m_lex_idcore_s0.tar.gz` via `sandboxctl call train`, and prepare our next unclaimed `[V2][130m]` single-factor candidate.
