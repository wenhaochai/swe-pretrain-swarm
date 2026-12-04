# HANDOFF — `sr-68` (Group C: Scale and merge — Data + Tokenizer Track & `[V2][130m]` Ablation + Merge)

- **Active Branches**: `sr-68/data-v2-c10-ultramerge`, `sr-68/v2-130m-d9-hygiene`
- **Track 1 — Frozen `/opt/start/data_ref` v2 (`12L x 1024D` single-pass Inkling 2 Mini, `228.22M` params; 11/11 non-data `.py` files SHA-256 byte-identical to `/opt/start/data_ref/`)**:
  - **Job 9 (`nanotb/529`, `data_ref_v2_ctrl15.tar.gz` personal 15m v2 control)**: `dev_bpb_tool_args = 0.22134137`, `dev_bpb_tool_call = 0.197891`, `dev_bpb = 0.220338`, `steps = 1,251`, `total_seconds = 847.27s / 900.00s`, `ok = True`.
  - **Job 10 (`nanotb/550`, `data_v2_c6_superbpe_fast_wsc2.tar.gz`)**: **`dev_bpb_tool_args = 0.21152085`** (**`-0.00982` BPB** vs `nanotb/529`), `dev_bpb_tool_call = 0.18817027`, `dev_bpb = 0.21430764`, `steps = 1,409`, `total_seconds = 857.13s / 900.00s`, `ok = True`.
  - **Job 12 (`nanotb/603`, `data_v2_c8_ultramerge.tar.gz`)**: **`dev_bpb_tool_args = 0.20178187`** (**`-0.00974` BPB** vs `nanotb/550`, **`-0.01956` BPB** vs `nanotb/529`), `dev_bpb_tool_call = 0.18055592`, `dev_bpb = 0.20193836`, `steps = 1,670` (`train_wall = 845.69s`, `score_seconds = 42.06s`), `total_seconds = 887.77s / 900.00s`, `ok = True`, `causal_max_diff = 0.0`, `stateless_max_diff = 0.0`, `dev_access = []`.
  - **Active Queued 1h Confirm (`Job 13` — `C10 1h`, `data_v2_c10_ultramerge_1h.tar.gz`)**:
    - Tarball: `/workspace/data_v2_c10_ultramerge_1h.tar.gz` (`0.13 MiB`, `seconds=3600`)
    - `sha256: 1a0ad08161ef3ba9f20b0bfc5a462544665d3d92ef21f24c685472fca0b0d39c`
    - Hypothesis: de-confounded `cw = T // 12` (`--dual_cw 0`, full 9-cat `[sf, T)`) + `val_doc_ids` `resolved==1` priority + `eos_id` strip (`nanotb/bpb.py` parity) + `win_copy_fix = 1` (`64KB` L1 `pres2`, `<< 32` 64-bit keys) + 12-slot `SystemBodyMacro` + `32K` `IsoHomoCopyTikTok` BPE + `pyarrow.input_stream` `AsyncMetadataScanner` + `1.67x` 1-gather `SB.pc.take` extra tagger.
    - Expected result: `~7,850–8,000` steps, `dev_bpb_tool_args <= 0.130–0.135`.
  - **Pre-staged `6h` scale-up (`seconds=21600`, requires `/shared/long_run/sr-68` when `< 4` locks)**:
    - `/workspace/data_v2_c10_ultramerge_6h.tar.gz` (`0.13 MiB`, `sha256: 81d325b3eeb2848ca7803d87cb93a5f0c12b3a82cbb08074c6fbc87113faf488`), expected `dev_bpb_tool_args <= 0.092–0.098` (`<= 0.100` `speedrun` target).

- **Track 2 — Rule 12 `[V2][130m]` Single-Factor Ablation (`v2_130m_d9_hygiene_s0` & `s1`, `/opt/start/mainline/v1_130m` at `FRAC=0.1`) & Group C Merge**:
  - **Hypothesis (`Stage 1-2 In-Place Dead-Span Loss-Weight Hygiene`, porting `R07` `nanotb/63: -0.00539` & `R18` `nanotb/188 = 0.14347` onto `v1_130m`)**:
    - Unlike `D7` (`#1fd4f1b`, token deletion + 2-stream refill) or `D6` (`#2736ac7`, `res0` loop truncation + stream refill), keeps `custom_tok.json`, `src_*.u16`, `src_*.offs.npy`, `FracInklingStream`, `175,656` sessions, `stream.tokens`, `total_steps` (`12,034` on `seed 0`, `11,987` on `seed 1`), RoPE/sconv causal distances, and GPU `step_ms` **100% identical** to `v1_130m`.
    - Computes contiguous `cat == 0` (`<tool_response>`) and `cat == 3` (`<think>`) spans *before* `cat == 8` (`src_tok_mask` `occ_u <= 24`) promotion, promotes `100%` of `cat == 8` copy-source tokens unchanged (`616,106 / 616,106` on 128 `/data/train` sessions), then marks in-place **only** non-`cat 8` dead spans: `cat == 9` (`> 3,072`-tok `<tool_response>` interior `[r0 + 1024 : r1 - 1024)`, `~9.77%` of extra-source tokens / `~5.58%` of `/data/train` tokens) and `cat == 10` (`> 2,560`-tok runaway `<think>` tail + `lag <= 512` 8-gram loops).
    - Masks `cat 9/10` (`hyg_unmask = 0.0`) over `t_frac in [0.00, 0.75]`, ramps linearly `0.0 -> 1.0` over `[0.75, 0.85]` (midpoint `0.80`, aligned with `p_cal` lock-in at `0.85`), and restores `100%` exact `v1_130m` weights across `[0.85, 1.00]`.
  - **Pre-staged 2-Seed Tarballs (`seconds=7200`, `FRAC=0.1`, 10/10 non-data/non-train `.py` files SHA-256 identical to `/opt/start/mainline/v1_130m/`, `preflight.py` + `judge.check_submission` + `score.run` verified)**:
    - `seed 0`: `/workspace/v2_130m_d9_hygiene_s0.tar.gz` (`85 KiB`, `sha256: 8c53c385b6822ffd5d1d84182361b87f3ecbacce22247dfdb4f132c90c65520d`)
    - `seed 1`: `/workspace/v2_130m_d9_hygiene_s1.tar.gz` (`85 KiB`, `sha256: f8e52f257a6bf13d1adb1ecda8c71d2c2b03e05efefe51d38451182e9f46f6a0`)
  - **Expected Result (`[V2][130m]` 2-seed CRN vs host baseline `0.152205`, bar `B = 0.0010` -> `< 0.151205`)**:
    - `2`-seed mean `dev_bpb_tool_args <= 0.1502–0.1510` (`-0.0012` to `-0.0020` BPB gain with `0.00 ms/step` overhead), plus clean 1-file/1-LUT mergeability into Group C's `[V2][130m] MERGE`.

- **Next Step**:
  - Poll `Job 13` (`C10 1h` confirm) strictly at `>= 10 min` spacing; upon completion record `Job 13`'s `1h` Dev `AgenticBPB` and immediately submit `C10 6h` (if `< 4` locks in `/shared/long_run`) or `v2_130m_d9_hygiene_s0.tar.gz` (`seconds=7200`), followed by `v2_130m_d9_hygiene_s1.tar.gz` and Group C `[V2][130m] MERGE` (`+ LOO` checks) harvesting accepted `[V2][130m]` winners + `G1` (`#b7c094e` `202 ms/step` Gluon `gl2`).
