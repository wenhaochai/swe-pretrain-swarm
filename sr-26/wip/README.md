# exp15-dataref-v2-treat15 (`sr-26`, Group B Data Track v2 — `STACK_w456`)

## 1. Frozen Trunk & Matched 15-Minute Baseline (`Job 9`)
- **Frozen Trunk (`/opt/start/data_ref/` v2, `0`-byte SHA-256 diff on all 12 non-data files vs `Job 9` & `Job 10`)**:
  12-layer `D=1024` single-pass `Inkling 2 Mini` (`228.22M` params, `loop_num_passes=1`, `full_attn_offset=3` -> full-32K attention at L3 & L9), exact relative-lag bias, `nanotb/463` `SPLIT_FAR=True` + `inkling_attnres_v2` with `torch.inference_mode()` safety.
- **Matched 15m Baseline (`Job 9` / `nanotb/489`, `sr-26/exp13-dataref-v2-ctrl15@044d816f`)**:
  - `dev_bpb_tool_args = 0.21611225` (`dev_bpb = 0.215313`, `steps = 1315`, `total_seconds = 848.15s`, `setup = 115.7s`)

## 2. Six-Wave Paired 2-Seed (`{1337, 2027}`) Unseen-Repo CRN Progression (`0` `/data/dev` Reads)

### Part A: Loss-Category Calibration, QMC Windowing, Setup I/O, & Curriculum (`CRN-96`, `48` steps)
| Arm | CLI Flags | s1337 | s2027 | Mean | dMean vs `exp14` | Verdict |
|---|---|---:|---:|---:|---:|---|
| `D0_ctrl` | *(data_ref v2 control)* | 3.02397 | 3.16831 | 3.09614 | +0.56042 | BASE |
| `exp14` (`S_D2_D3b_D6`) | `--win_local_cats 1 --arg_qmc_win 1 --extra_off_gil 1` | 2.37305 | 2.69840 | 2.53572 | +0.00000 | `Job 10` |
| `W4_D9_lrint_cool` | `--lrint_pure_cool 1` | 2.34858 | 2.68889 | 2.51873 | -0.01699 | **KEEP (2/2)** |
| `W4_D11b_copysafe` | `--copysafe_ramp 1` | 2.36949 | 2.69112 | 2.53030 | -0.00542 | **KEEP (2/2)** |
| `STACK_w45` | `exp14` + `--lrint_pure_cool 1 --copysafe_ramp 1` | 2.34503 | 2.68206 | 2.51355 | -0.02218 | **KEEP (2/2)** |
| `W5_E3_fast_setup_io` | `STACK_w45` + `--fast_setup_io 1` | 2.34503 | 2.68206 | 2.51355 | -0.02218 | **KEEP (bit-exact + faster setup)** |

### Part B: Real-Metadata Partial-Epoch vs Multi-Epoch Selection Physics (`CRN-240`, `58` repos, `res1=71.7%`)
| Horizon Regime | Arm | `(tier_a, repo_a, res0_rel, dup_rel)` | s1337 | s2027 | Mean | dMean | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| `48` steps (`rho=0.38 < 0.62`, 15m partial-epoch) | `R240_ctrl_w45` | `(0.75, 0.50, 0.16, 0.22)` | 2.37378 | 2.38468 | 2.37923 | +0.00000 | BASE |
| `48` steps (`rho=0.38 < 0.62`, 15m partial-epoch) | **`R240_15m_wide64`** | **`(0.64, 0.48, 0.22, 0.25)`** | **1.83415** | **2.12914** | **1.98164** | **-0.39759** | **KEEP (2/2)** |
| `112` steps (`rho=0.89 >= 0.62`, multi-epoch) | **`R240_1h_ctrl_w45`** | **`(0.75, 0.50, 0.16, 0.22)`** | **1.56631** | **1.50617** | **1.53624** | **+0.00000** | **KEEP FOR >=1h** |
| `112` steps (`rho=0.89 >= 0.62`, multi-epoch) | `R240_1h_wide64` | `(0.64, 0.48, 0.22, 0.25)` static | 1.58405 | 1.50721 | 1.54563 | +0.00939 | Wraparound penalty |

## 3. Seven Active Components in `exp15-dataref-v2-treat15` (`STACK_w456`)
1. **`D2` (`--win_local_cats 1`)**: Exact window-local `cat 6/7/8` recalibration via `O(M log M)` composite-key `span_ref`.
2. **`D3b` (`--arg_qmc_win 1`)**: `<tool_args>`-density golden-ratio Weyl QMC window placement in `one_win_per_sess`.
3. **`D6` (`--extra_off_gil 1`)**: Lock-free `/dev/shm` Lamport SPSC ring subprocesses (`0.119 ms/pop`, C `zlib`, `pyarrow`-free workers).
4. **`D9` (`--lrint_pure_cool 1`)**: WSD LR-integral pure-`<tool_args>` cooldown (`stage1_end=0.10`, `stage2_end=0.45`, `anneal=[0.35, 0.76]`, `anneal_min=0.03`, `anneal_min_dead=0.01`, `anneal_min_src=0.06`).
5. **`D11b` (`--copysafe_ramp 1`)**: Linear `q/16` prefix warmup ramp on `cat != 7` tokens across `[min_warm, ctx_warmup)`.
6. **`E3` (`--fast_setup_io 1`)**: 100% SHA-256 bit-exact fast setup combining pre-import `RAYON_NUM_THREADS` cap (`sr-20` / `sr-28`), batched parallel `fit_copy_tokenizer` slice decode + `64 KB` L1 `pres2[65536]` bigram filter (`sr-27`), combined `_dec_and_enc_np` retok, and 1-gather zero-copy `pc.take` + multi-process pretag.
7. **`W6D` (`--horizon_wide64 1`)**: Dimensionless primary-horizon selection de-clamping (`rho = est_horizon_prim / tot_eff < 0.62 -> wide64 (0.64, 0.48, 0.22, 0.25)` for 15m partial-epoch; preserves `(0.75, 0.50, 0.16, 0.22)` for `>=1h` multi-epoch).
