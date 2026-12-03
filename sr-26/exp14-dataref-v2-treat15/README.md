# exp14-dataref-v2-treat15 (`sr-26`, Group B Data Track v2)

## 1. Frozen Trunk & Matched 15-Minute Baseline (`Job 9`)
- **Frozen Trunk (`/opt/start/data_ref/` v2, `0` diff on `model.py`, `optim_zero1.py`, and all kernels)**:
  12-layer `D=1024` single-pass `Inkling 2 Mini` (`228.22M` params, `loop_num_passes=1`, `full_attn_offset=3` -> full-32K attention at L3 & L9), exact relative-lag bias, `nanotb/463` `SPLIT_FAR=True` + `inkling_attnres_v2` with `torch.inference_mode()` safety.
- **Matched 15m Baseline (`Job 9`, `sr-26/exp13-dataref-v2-ctrl15@044d816f`)**:
  - `dev_bpb_tool_args = 0.216112` (`dev_bpb = 0.215313`, `dev_bpb_tool_call = 0.193265`)
  - `steps = 1315`, `train_wall_seconds = 805.56s`, `score_seconds = 42.57s`, `total_seconds = 848.15s` (`budget = 900s`, `target_train_wall = 790.0s`)
  - Measured GIL bottleneck in `Job 9`: `step_s = 0.4359s` (`[prof_cuda_events] 436.50ms`) before `/data/train/extra` starts (`t < 0.25`), degrading to `0.5610s` EMA (`580.1 ms/step` real wall across steps `380..954`) during `[0.25, 0.76]` in-process Python extra streaming (`~189` lost `32K x 8` steps in 15m).

## 2. Three-Wave Paired 2-Seed (`{1337, 2027}`) Unseen-Repo CRN Ablation (`0` `/data/dev` Reads)
All candidates were screened on a repo-disjoint `/data/train` split with official `nanotb/score.py` + `bpb.py` `AgenticBPB` (`|REF_exp13 - D0_ctrl| = 0.0000000`):

| Arm | CLI Flags | s1337 | s2027 | Mean | dMean vs D0 | Verdict |
|---|---|---:|---:|---:|---:|---|
| `D0_ctrl` | *(data_ref v2 control)* | 3.02397 | 3.16831 | 3.09614 | +0.00000 | BASE |
| `D1_crop_bos` | `--crop_bos_align 1` | 2.98279 | 3.17373 | 3.07826 | -0.01788 | DROP (1/2) |
| `D5_nonskip_ex` | `--pass_gated_nonskip_extra 1` | 3.02306 | 3.27784 | 3.15045 | +0.05431 | DROP (1/2) |
| `D6_off_gil_ex` | `--extra_off_gil 1` | 2.99138 | 3.12685 | 3.05911 | -0.03703 | **KEEP (2/2 + reclaims GIL stall)** |
| `D2_winloc_cat` | `--win_local_cats 1` | 2.92822 | 3.13770 | 3.03296 | -0.06317 | **KEEP (2/2)** |
| `D3a_swa_only` | `--ctx_warmup_swa 24` | 2.79693 | 3.11332 | 2.95512 | -0.14102 | DROP (hurts `D3b` by `+0.065`; L3/L9 are full-32K) |
| `D4_camel_bpe` | `--tok_camel_clean 1` | 2.80313 | 2.63686 | 2.72000 | -0.37614 | DROP (`+0.147` negative interaction with `D3b`) |
| `D3b_qmc_only` | `--arg_qmc_win 1` | 2.43639 | 2.72255 | 2.57947 | -0.51667 | **KEEP (2/2)** |
| `S_D2_D3b` | `--win_local_cats 1 --arg_qmc_win 1` | 2.40478 | 2.70984 | 2.55731 | -0.53883 | **WIN (2/2, beats D3b)** |
| **`S_D2_D3b_D6`** | **`--win_local_cats 1 --arg_qmc_win 1 --extra_off_gil 1`** | **2.37305** | **2.69840** | **2.53572** | **-0.56042** | **GLOBAL OPTIMUM (2/2)** |

## 3. Active Components in `exp14-dataref-v2-treat15` (`S_D2_D3b_D6`)
1. **`D2` (`--win_local_cats 1`)**: Exact window-local `cat 6/7/8` (`args_synth` / `args_copy` / `copy_src`) recalibration inside cropped `32K` windows via `O(M log M)` composite-key `span_ref` (`7 -> 6` when nearest antecedent bigram lies before `w_lo`; `8 -> 0/3` when earliest consumer lies after `w_hi`).
2. **`D3b` (`--arg_qmc_win 1`)**: `<tool_args>`-density-weighted golden-ratio Weyl quasi-Monte Carlo (`phi^-1 = 0.61803398875`) window placement in `one_win_per_sess` across long (`L > T`) trajectories.
3. **`D6` (`--extra_off_gil 1`)**: Lock-free `/dev/shm` (`tmpfs`) Lamport SPSC ring-buffer worker subprocesses (`0.119 ms/pop`, 2 MB C `zlib` chunked `.jsonl.gz` streaming, zero `pyarrow` import in workers, vectorized `_LiteTagger.tag_session_with_span_ref`), removing 100% of extra-stream gzip+BPE+regex work from `train.py`'s Python GIL.
