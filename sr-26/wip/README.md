# exp15-dataref-v2-treat15 (`sr-26`, Group B Data Track v2 — `STACK_w45`)

## 1. Frozen Trunk & Matched 15-Minute Baseline (`Job 9`)
- **Frozen Trunk (`/opt/start/data_ref/` v2, `0` diff on all 12 non-data files)**:
  12-layer `D=1024` single-pass `Inkling 2 Mini` (`228.22M` params, `loop_num_passes=1`, `full_attn_offset=3` -> full-32K attention at L3 & L9), exact relative-lag bias, `nanotb/463` `SPLIT_FAR=True` + `inkling_attnres_v2` with `torch.inference_mode()` safety.
- **Matched 15m Baseline (`Job 9` / `nanotb/489`, `sr-26/exp13-dataref-v2-ctrl15@044d816f`)**:
  - `dev_bpb_tool_args = 0.21611225` (`dev_bpb = 0.215313`, `steps = 1315`, `total_seconds = 848.15s`)
  - Diagnosed two orthogonal bottlenecks beyond `exp14` (`S_D2_D3b_D6`, `Job 10`):
    1. `anneal_end = 1.0` left non-target scaffolding active all the way to `t = 1.0`, starving `ema_start = 0.77` / `swa_start = 0.80` of pure `<tool_args>` LR-integral (`winner=final (gain=+0.00000)` in `Job 9`).
    2. `ctx_warmup = 256` zeroed `cat != 7` loss weights across `[16, 256)` on cropped windows even though full-32K L3/L9 + relative-lag attention can supervise prefix `<tool_args>` synthesis once past token `16`.

## 2. Five-Wave Paired 2-Seed (`{1337, 2027}`) Unseen-Repo CRN Progression (`0` `/data/dev` Reads)
All candidates were screened on a repo-disjoint `/data/train` split with official `nanotb/score.py` + `bpb.py` `AgenticBPB`:

| Arm | CLI Flags | s1337 | s2027 | Mean | dMean vs `exp14` | Verdict |
|---|---|---:|---:|---:|---:|---|
| `D0_ctrl` | *(data_ref v2 control)* | 3.02397 | 3.16831 | 3.09614 | +0.56042 | BASE |
| `exp14` (`S_D2_D3b_D6`) | `--win_local_cats 1 --arg_qmc_win 1 --extra_off_gil 1` | 2.37305 | 2.69840 | 2.53572 | +0.00000 | `Job 10` |
| `CTRL_exp15_pad2k` | `exp14` + 2048-tok zero-pad guard for short `tokens.bin` | 2.37305 | 2.69840 | 2.53572 | +0.00000 | PARITY |
| `W4_D9_lrint_cool` | `--lrint_pure_cool 1` | 2.34858 | 2.68889 | 2.51873 | -0.01699 | **KEEP (2/2)** |
| `W4_D11b_copysafe` | `--copysafe_ramp 1` | 2.36949 | 2.69112 | 2.53030 | -0.00542 | **KEEP (2/2)** |
| **`STACK_w45` (`exp15`)** | **`exp14` + `--lrint_pure_cool 1 --copysafe_ramp 1`** | **2.34503** | **2.68206** | **2.51355** | **-0.02218** | **NEW OPTIMUM (2/2, `-0.58259` vs `D0`)** |

*(Falsified Wave 4–5 arms kept disabled at `0`: `W4_D7_sync_ns`, `W4_D8_ex_qmc`, `W4_D10_dead_sharp`, `B160_D11a_singcap`, `W5_E1a_clean_c8`, `W5_E1_causal_elide3g`, `W5_E2_jsonsep_bpe`.)*

## 3. Active Components in `exp15-dataref-v2-treat15` (`STACK_w45`)
1. **`D2` (`--win_local_cats 1`)**: Exact window-local `cat 6/7/8` recalibration via `O(M log M)` composite-key `span_ref`.
2. **`D3b` (`--arg_qmc_win 1`)**: `<tool_args>`-density golden-ratio Weyl QMC window placement in `one_win_per_sess`.
3. **`D6` (`--extra_off_gil 1`)**: Lock-free `/dev/shm` Lamport SPSC ring subprocesses (`0.119 ms/pop`, C `zlib`, `pyarrow`-free workers).
4. **`D9` (`--lrint_pure_cool 1`)**: WSD LR-integral pure-`<tool_args>` cooldown (`stage1_end=0.10`, `stage2_end=0.45`, `anneal=[0.35, 0.76]`, `anneal_min=0.03`, `anneal_min_dead=0.01`, `anneal_min_src=0.06`) completing curriculum annealing right before `ema_start=0.77` / `swa_start=0.80` while preserving a `0.06` copy-source anchor.
5. **`D11b` (`--copysafe_ramp 1`)**: Linear `q/16` prefix warmup ramp on `cat != 7` tokens across `[min_warm, ctx_warmup)` (`[16, 256)` at `32K`), supervising early-window `<tool_args>` synthesis without noisy copy-induction gradients.
