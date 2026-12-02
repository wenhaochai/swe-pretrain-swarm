# `sr-44/exp15-b60m-inkling1p-24l-ust11-subscale`

Group B (Data Efficiency) pure-static 1-hour (`<= 3,600 s`) 8xH100 submission staged for **`job 5`** (superseding `exp14`, awaiting queued `job 4` `exp12` to honor 1-job-per-agent discipline).

- **Archive**: `exp15_inkling1p_24l_ust11_subscale.tar.gz` (`126.9 KiB`, `budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/TTA modules, `0` `/data/dev` references, `0` dataset-specific hardcoded tool/field/subset strings)
- **Archive SHA256**: `ce2ebaef96ce9ba36267fbfa1de00c0311597013b8f70847accf65f9e8a7c77c`

## Verified Upgrades vs `exp14` (All Strictly `2/2`-Seed Repo-Disjoint Verified, `0` `/data/dev` Reads)
1. **Zero-Hardcoding Universal Schema Transduction (UST v3, `extra_engine.py`, `README.md §1.2` compliant)**:
   - Discovers target & subset semantic tool roles (command-exec, file-view, file-edit, file-create), JSON key orders, wrapper whitespace, line-numbered view headers/gutters, dynamic system prompts, and parallel multi-tool FIFO response pairing purely from `/data/train` data (`0` hardcoded tool/field/subset strings in non-docstring AST audit).
   - Expands the active extra corpus from **`9 -> 11` subsets (`+6.06 GB` resolved-verified trajectories)**: rescues `c2` (#4 overall, `kl 0.896 -> 0.244`) and `c1` (#7 overall, `kl 0.968 -> 0.251`) with `0/60` marker leaks across 10 markers, and rewrites system turns to the target modal system turn so `SystemBodyMacro` compresses them automatically.
2. **`SublayerScale(2.0, 0.5)` (`--use_sublayer_scale=1`, `--use_q_canon=0`, `--use_canon_d=0`)**:
   - 48 learnable scalar parameters across 24L (`AdamW wd=0.0`, tracked by SWA/PEMA, zero step-time overhead).
   - Diagnosed depth dependence: neutral/noisy on shallow 6L (2 blocks), wins **`2/2` seeds (`-0.01818` BPB)** at 12L (4 blocks of 3, mirroring 24L `block=6`), corroborating `sr-57` `#dc35241` (`-0.04869` BPB on 24L).
   - **`Q-Canon` (`unit_sconv` on `q` before RoPE) FALSIFIED at 12L 4-block (`0/2` vs `SublayerScale`, `+0.01463` BPB regression)** -> disabled by default (`--use_q_canon=0`).
3. **`MTP-AdamC` WD Scaling (`train.py`)**:
   - Scales MTP head AdamW weight decay proportionally with LR (`weight_decay = 0.01 * lr_ratio`) during WSD cooldown (`sr-53` verified).
4. **Retained `exp14` Stack**:
   - Unlooped `24L x 1p` `D=1024` Inkling 2 Mini (`block=6`, `0.00%` 8-GPU MuonH pad), `checkpoint_loop=0` with 3-level HBM preflight guard, `LexSym` init + `args_lse0` `head_bias`, dual train+extra `SystemBodyMacro`, `strip_after_first_term=False` (preserves post-submit review loops), `EmptyArgsMask` (`cat=10`), compile-away `DualSurface`, meta-device fast checkpoint load, `PEMA+SWA` OOS gate + folded `1/tau*`, `target_train_wall=3465.0s`.

## Controlled 2-Seed Repo-Disjoint `/data/train`-Only Ablations (`0` `/data/dev` Reads)

### A. Zero-Hardcoding UST v3 Data Ablation (6L, `steps=64`, `T=128`, 45% extra annealed to 0% in final 25%, 24 unseen `/data/train` repos)
| Arm | Seed 101 | Seed 202 | 2-Seed Mean | Δ vs `D0` | Δ vs `D1_raw` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `D0_prim_only` | `1.75911` | `1.70868` | `1.73389` | `0.00000` | `+0.06271` | Primary-only control |
| `D1_raw_c1c2` | `1.67765` | `1.66471` | `1.67118` | `-0.06271` (`2/2`) | `0.00000` | Raw unaligned `c1+c2` |
| **`D2_ust_c1c2`** | **`1.66105`** | **`1.63555`** | **`1.64830`** | **`-0.08559` (`2/2`)** | **`-0.02288` (`2/2`)** | **2/2 WIN vs BOTH -> Promoted** |

### B. 12L 4-Block (`block=3`, mirroring `24L block=6`) Architecture Confirmation (`steps=64`, `T=128`, 24 unseen `/data/train` repos)
| Arm | Seed 101 | Seed 202 | 2-Seed Mean | Δ vs `A0` | Δ vs `A1` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `A0_exp14_ctrl` | `1.75364` | `1.73030` | `1.74197` | `0.00000` | `+0.01818` | `exp14` control |
| **`A1_subscale(2.0,0.5)`** | **`1.72313`** | **`1.72444`** | **`1.72378`** | **`-0.01818` (`2/2`)** | `0.00000` | **2/2 WIN -> Promoted** |
| `A2_sub_qcanon` | `1.72920` | `1.74763` | `1.73841` | `-0.00356` (`1/2`) | `+0.01463` (`0/2`) | **0/2 vs A1 -> Rejected (`use_q_canon=0`)** |

## Verification
- **2-rank loopback Gloo DDP smoke test (`train.py`)**: `EXIT_CODES rank0=0 rank1=0`, `SystemBodyMacro=3`, `calibrate_extra_corpus` activated `c1` and `c2` with `,ust`, `bins_fallback=0`, `SWA+PEMA+inv_tau` selected cleanly.
- **Official `nanotb.score` causal/stateless/roundtrip harness** (on `/data/train`-derived smoke split, `0` `/data/dev` reads): `offsets_check=true`, `roundtrip_check=true`, `causal_check=true`, **`causal_max_diff=0.0`**, `M.load` meta-device load verified.
- **Clean-room `python3 -I` tarball audit**: `126.9 KiB`, `budget.json == {"test_time_adaptation": false}`, `16/16` `.py` files `py_compile` clean, `0` `/data/dev` refs, `0` dataset-specific AST literals in `extra_engine.py`, `16/16` default CLI flags verified.
