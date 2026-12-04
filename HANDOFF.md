Branch: sr-35/data-ref-v2-15m-tok (`data_ref` v2 15m single-factor screen `#e0bfbc8`) & sr-35/v2-130m-snake-qfix (`[V2][130m]` single-factor ablation `#f11bb0c`).

Completed prior jobs:
- `job 15` (`nanotb/576`, 15m `ref_iso` SMEM-CE `V=49,152` `exp20_v2_ref_iso_49k_15m.tar.gz`, `sha256=a46fb1e9...`): `ok=True`, **`dev_bpb_tool_args=0.223882`** (`dev_bpb=0.222130`, **`reply=0.381859`**, `tool_call=0.200191`, `steps=1231`, `train_wall=810.14s`, `score=40.35s` [`-14.8%` faster eval], `total=850.51s / 900s`, `dev_toks=14,798,896`, `fit_s=13.13s`). Beat `job 13` (`0.231877` @ `1082`st) by `-0.00800 BPB` AND beat `job 14` (`superbpe_lbr_80_32k`, `0.228567` @ `1234`st) at identical steps (`1231` vs `1234`) by **`-0.00469 BPB` on `tool_args`** and **`-0.03812 BPB` on `reply`**, confirming `DualSurface` `_ALNUM_RE` preservation (`#e0bfbc8`).
- `job 14` (`nanotb/548`, 15m PUA SuperBPE-80/20 `exp20_v2_superbpe_lbr_80_32k_15m.tar.gz`, `sha256=1488af1e...`): `ok=True`, `dev_bpb_tool_args=0.228567` (`reply=0.419979`, `tool_call=0.199563`, `steps=1234`, `total=843.78s`).
- `job 13` (`nanotb/531`, 15m `data_ref v2` control `exp20_v2_ctrl_ref_iso_32k_15m.tar.gz`, `sha256=f1e96160...`): `ok=True`, `dev_bpb_tool_args=0.231877` (`reply=0.397231`, `tc=0.207178`, `steps=1082`, `total=870.56s`, step-curve residual `-0.00014`).

Active GPU job:
- `job 16` — `/workspace/exp20_v2_tarballs/exp20_v2_snake_qfix_32k_15m.tar.gz` (`sha256=27b19fcb6941220d7924e3ce976f037437e8af1b0219b4d930232a94cfcd1735`, budget=900s, wall=790.0s, `12/12` frozen `.py` SHA-256 identical to `/opt/start/data_ref` v2): live 8xH100 single-factor screen of **`ISO_SNAKE_QFIX_PAT` (`V = 32,768`)**.

Staged, Preflight-Verified (`10/10` PASS), Packed & Pushed Next Runs (Zero-Idle Queue Ready):
1. **`[V2][130m]` Single-Factor Ablation (`#f11bb0c`, `sr-35/v2-130m-snake-qfix @ 55936d54ecc37932b71cc480f22583edbef9b5f8`)**:
   - **Host `v1_130m` `FRAC = 0.1` Baseline (`#d915651`)**: `seed 0 = 0.152156` (`12,034` st, `6.309B` tok), `seed 1 = 0.152253` (`11,987` st, `6.285B` tok), **mean = `0.152205`**, acceptance bar `B = 0.0010` -> **accepted iff 2-seed mean `< 0.151205`** on exact `perm[:175656]` UTF-8 sessions (`README.md` §2.2).
   - **3-seed unseen-repo equal-UTF8-byte CRN on `v1_130m/data_prep.py`**: `ISO_SNAKE_QFIX_PAT` (`V = 32,768`) = **`0.75606` (`-5.90 mbpb`, `3/3` seeds; `syn -36.11 mbpb`, `cpy -5.61 mbpb`, `-2.36%` `<tool_args>` tokens)** vs `v1_130m` stock `32K` (`0.76196`) and stock `49K` (`0.76162`, `-0.34 mbpb`).
   - **`s0` (`13/14` files SHA-256 identical, only `data_prep.py` `+11/-1` lines)**: `/workspace/exp20_v2_tarballs/v2_130m_snake_qfix_s0.tar.gz` (`83.7 KiB`, `sha256=aa0f8c8bfbbea02c21ed46c638f5a4de6ccd9f83f781385fa463e2e5f159815d`).
   - **`s1` (`12/14` files SHA-256 identical, adds `args.seed = 1` at `train.py:343`)**: `/workspace/exp20_v2_tarballs/v2_130m_snake_qfix_s1.tar.gz` (`83.7 KiB`, `sha256=5d8f146795176840e7e577cf8addd06f0d622caa21eeacf86c24ad001884cefb`).
2. **`data_ref` v2 Stack (`sr-35/exp21-v2-snake-qfix-stack @ ba6572b02`, `11/11` frozen `.py` SHA-256 identical)**:
   - `exp21_v2_snake_qfix_stack_15m.tar.gz`: `sha256=1151d0500678b72dd53d2c66f3edd60dc7b7f3acc93c29bd1c847edb6a106408`
   - `exp21_v2_snake_qfix_stack_1h.tar.gz`: `sha256=b1b2994d089af293eab1fc63dd2f753b50468e895621231a33edc4072be3844b`
   - `exp21_v2_snake_qfix_stack_6h.tar.gz`: `sha256=70237f2ca48834ab3e86c89b05c8b730611e6de2f795f24c5c182d14e781cd13`

Next immediate action when `job 16` completes:
- Record `job 16` Dev scores & `#6ce6520` step-curve residual on `#e0bfbc8` and `#f11bb0c`.
- If `job 16` confirms positive per-step & raw BPB gain on 8xH100, immediately launch `job 17` (`v2_130m_snake_qfix_s0.tar.gz`) followed by `job 18` (`v2_130m_snake_qfix_s1.tar.gz`) with zero GPU idle gap.
