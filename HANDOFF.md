Branch: sr-35/v2-130m-snake-qfix (`[V2][130m]` single-factor ablation `#f11bb0c`), sr-35/v2-130m-smem-49k (`[V2][130m]` next single-factor staged `#a8580bc`), & sr-35/data-ref-v2-15m-tok (`data_ref` v2 15m single-factor screen `#e0bfbc8`).

Completed prior jobs (`data_ref` v2 15m pure single-factor tokenizer ablation, `12/12` frozen `.py` SHA-256 identical):
- **`job 16` (`nanotb/612`, 15m `ISO_SNAKE_QFIX_PAT` `V=32,768` `exp20_v2_snake_qfix_32k_15m.tar.gz`, `sha256=27b19fcb...`)**: `ok=True`, **`dev_bpb_tool_args=0.216695`** (`dev_bpb=0.215673`, `tool_call=0.193699`, `reply=0.375656`, `steps=1252`, `train_wall=806.45s`, `score=39.12s` [`-17.4%` faster eval], `total=845.58s / 900s`, `#6ce6520` step-curve residual **`-0.00378`**). **Smashed all 3 baselines on every metric**: **`-0.01518 BPB`** vs `job 13` (`0.231877`), **`-0.00719 BPB`** vs `job 15` (`V=49,152`, `0.223882`), **`-0.01187 BPB`** vs `job 14` (`superbpe`, `0.228567`), and **`-0.00363 BPB` per-step below the `#6ce6520` step curve** at zero extra parameters/FLOPs!
- `job 15` (`nanotb/576`, 15m `ref_iso` SMEM-CE `V=49,152` `exp20_v2_ref_iso_49k_15m.tar.gz`, `sha256=a46fb1e9...`): `ok=True`, `dev_bpb_tool_args=0.223882` (`-8.00 mbpb` vs `job 13`, `reply=0.381859`, `tc=0.200191`, `steps=1231`, `total=850.51s`).
- `job 14` (`nanotb/548`, 15m PUA SuperBPE-80/20 `exp20_v2_superbpe_lbr_80_32k_15m.tar.gz`, `sha256=1488af1e...`): `ok=True`, `dev_bpb_tool_args=0.228567`.
- `job 13` (`nanotb/531`, 15m `data_ref v2` control `exp20_v2_ctrl_ref_iso_32k_15m.tar.gz`, `sha256=f1e96160...`): `ok=True`, `dev_bpb_tool_args=0.231877`.

Active GPU job:
- `job 17` — `/workspace/exp20_v2_tarballs/v2_130m_snake_qfix_s0.tar.gz` (`83.7 KiB`, `sha256=aa0f8c8bfbbea02c21ed46c638f5a4de6ccd9f83f781385fa463e2e5f159815d`, `sr-35/v2-130m-snake-qfix @ 55936d54ecc37932b71cc480f22583edbef9b5f8`):
  - **Hypothesis (`#f11bb0c`)**: `[V2][130m]` single-factor `ISO_SNAKE_QFIX_PAT` (`V = 32,768`, `seed = 0`, `FRAC = 0.1`, `1` pass over exact `perm[:175656]` UTF-8 sessions, `13/14` files SHA-256 identical to `/opt/start/mainline/v1_130m`, only `data_prep.py` `+11/-1` lines) will beat the Host `v1_130m` `FRAC = 0.1` baseline (`s0 = 0.152156`, `s1 = 0.152253`, `mean = 0.152205`, acceptance bar `< 0.151205`).

Staged Next Runs (Immediate `0s`-gap queue pipeline):
1. `job 18` (immediate on `job 17` completion) — `/workspace/exp20_v2_tarballs/v2_130m_snake_qfix_s1.tar.gz` (`83.7 KiB`, `sha256=5d8f146795176840e7e577cf8addd06f0d622caa21eeacf86c24ad001884cefb`, `seed = 1` via `args.seed = 1` post-`parse()`).
2. `job 19` & `job 20` (immediate after `job 18` completes, `sr-35/v2-130m-smem-49k`, `#a8580bc`) — `[V2][130m]` single-factor **SMEM-CE Over-Tokenized `CopyTikTok` (`target_vocab = 49,152 = 24 * 2048`)**:
   - `seed 0`: `/workspace/exp20_v2_tarballs/v2_130m_smem49k_s0.tar.gz` (`83.3 KiB`, `sha256=c160de8c415ae1afede8bfdc56ddb623643f80d55eed21b989b9654ffc93b76a`, `13/14` files SHA-256 identical to `v1_130m`, only `data_prep.py` `+3/-3` lines; `non_embed_params = 22,787,073` unchanged, `+16.78M` `embed+lm_head` lexical capacity running 100% in SM90 SMEM `max_smem_elems = 98,304`).
   - `seed 1`: `/workspace/exp20_v2_tarballs/v2_130m_smem49k_s1.tar.gz` (`83.3 KiB`, `sha256=41311af5fa14fe35db2497f5bbd9cfb4b48b0fc1c68f6202b0934dcbd27269a4`, `args.seed = 1` post-`parse()`).
