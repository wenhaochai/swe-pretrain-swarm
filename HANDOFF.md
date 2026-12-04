Branch: sr-35/exp21-v2-snake-qfix-stack (11/11 frozen non-data .py files SHA-256 identical to /opt/start/data_ref v2 12Lx1024D Inkling 2 Mini; issue #e0bfbc8).
Completed prior jobs:
- `job 15` (`nanotb/576`, 15m `ref_iso` SMEM-CE `V=49,152` `exp20_v2_ref_iso_49k_15m.tar.gz`, `sha256=a46fb1e9...`): `ok=True`, **`dev_bpb_tool_args=0.223882`** (`reply=0.381859`, `tool_call=0.200191`, `steps=1231`, `score=40.35s`, `total=850.51s`). Beat `job 13` (`0.231877` @ `1082`st) by `-0.00800 BPB` and `job 14` (`0.228567` @ `1234`st) by `-0.00469 BPB`.
- `job 14` (`nanotb/548`, 15m PUA SuperBPE-80/20 `exp20_v2_superbpe_lbr_80_32k_15m.tar.gz`, `sha256=1488af1e...`): `ok=True`, `dev_bpb_tool_args=0.228567` (`steps=1234`, `total=843.78s`).
- `job 13` (`nanotb/531`, 15m `data_ref v2` control `exp20_v2_ctrl_ref_iso_32k_15m.tar.gz`, `sha256=f1e96160...`): `ok=True`, `dev_bpb_tool_args=0.231877` (`steps=1082`, `total=870.56s`).
Active GPU job:
- `job 16` (`exp20_v2_snake_qfix_32k_15m.tar.gz`, `sha256=27b19fcb6941220d7924e3ce976f037437e8af1b0219b4d930232a94cfcd1735`, pure single-factor `ISO_SNAKE_QFIX_PAT` at `V=32,768` on `sr-35/data-ref-v2-15m-tok`).
Staged stack on this branch (`exp21_v2_snake_qfix_stack_{15m,1h,6h}`):
- Base: `sr25_exp20` (`nanotb/575 = 0.189870` @ 15m, `1,727` steps; auto-reverts `wide64=False -> 0.75/0.50/0.16/0.22` at `>=0.62` epoch matching `nanotb/580 = 0.135668` @ 1h).
- Orthogonal verified improvements (`11/11` frozen `.py` SHA-256 identical to `/opt/start/data_ref/`):
  1. `ISO_SNAKE_QFIX_PAT` (`--tok_mode snake_qfix`, `--tok_mode ref_iso` supported) wired through `AsyncTokenizerFitter` & inline fallback.
  2. `12-slot SystemBodyMacro` (`sys_counts.most_common(12)`).
  3. Exact left-cropped orphan-copy promotion `_retag_left_cropped_c7` (`cat 7 -> cat 6` when `first_q[inv] >= i_arg`, preserving 100% of forward `cat 8` antecedents) in both `train.py` (`StageLoader`) and `extra_stream.py`.
  4. Safe `score_reserve_s`: `55.0s` (`15m`), `65.0s` (`1h`), `180.0s` (`6h`).
- Packed tarballs:
  - `exp21_v2_snake_qfix_stack_15m.tar.gz`: `sha256=1151d0500678b72dd53d2c66f3edd60dc7b7f3acc93c29bd1c847edb6a106408`
  - `exp21_v2_snake_qfix_stack_1h.tar.gz`: `sha256=b1b2994d089af293eab1fc63dd2f753b50468e895621231a33edc4072be3844b`
  - `exp21_v2_snake_qfix_stack_6h.tar.gz`: `sha256=70237f2ca48834ab3e86c89b05c8b730611e6de2f795f24c5c182d14e781cd13`
