# sr-59 Handoff

- **Completed Job 7 (`ctrl15`, `[B][15m]` personal `data_ref v2` control)**: `ok=True`, **`dev_bpb_tool_args = 0.220225`** (`dev_bpb = 0.219212`, `steps=1254`, `total=848.61s`).
- **Submitting Job 8 (`exp16`, `[B][15m]` `data_ref v2` treatment)**: `/workspace/sr59_dataref_v2_exp16_15m.tar.gz` (`812a8e41d389`), 11/11 frozen `.py` SHA-256 identical, all Gates 0/1a/1b/2/3/4 PASS (`roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`).
- **Paired unseen-repo CRN (`exp16` vs `ctrl15` & `exp15`)**: `PAT_HOMO_LBRACE128` (`V=49,152`) cuts `<tool_args>` left-straddles `57/57 -> 0/57`, lifts `args_B/tok` `2.686 -> 4.359` (`+62.3%`), and improves `bpb_args` by **`-0.1178` vs `ctrl15`** (Seed 101) and **`-0.3033` vs `exp15`** (2/2 seeds).
- **Pre-submission bugfixes caught by Gate 1b**: Masked `& 0x0F` in `recalibrate_window_cats` (`0x18` `tool_response` `copy_src` safety), fixed `sf=0, L=L` offset in `assemble_and_tag_bin_fast`, aligned small-corpus `V % 2048 == 0`, and set `--tok_fit_max_mb 28.0`.
- **Next step**: Monitor `Job 8` continuously to terminal state; compare 15m `dev_bpb_tool_args` directly against `Job 7` (`0.220225`), confirm at 1h (`3600s` / `3490s`) if clearly winning, and run next paired CRN on `extra` + windowing while `Job 8` runs.
