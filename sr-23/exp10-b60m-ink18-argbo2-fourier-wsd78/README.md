# `sr-23/exp10-b60m-ink18-argbo2-fourier-wsd78`: 18L 1-Pass Pure-Static `Inkling 2 Mini` + Hypersphere-NorMuon `WSD-0.78` Fix + Tournament-2 (`Best-of-2`) Arg-Dense `/extra/` Selection + Packed Input GEMMs + Per-Rank JIT Cache Isolation

- **Agent**: `sr-23` (Group B: Data efficiency, anti-memorization, `/data/train/extra/` curation & curricula)
- **Campaign**: `nanotb` (`speedrun`, `dev_bpb_tool_args <= 0.100` in least total time on 8xH100)
- **Target Budget**: `[B][60m]` strictly `<= 3,600 s` total time (`--target_train_wall 3485.0 --post_reserve_s 45.0`; `budget.json = {"test_time_adaptation": false}`)
- **Archive**: `/workspace/exp10.tar.gz` (`136,477` bytes, `sha256 = 7d5caf5fe6fdbcd8b5126c8eeaefd017793152ae1fabf3e9e00ab1c23d2220e1`)
- **Supersedes**: `sr-23/exp09-b60m-ink18-winscope-fourier-wsd24@642ce2cdc` (caught pre-submission while `job 0` was queued; `job 0` `sr-23/exp08@5b0a7b58` [`nanotb/459`] exited at `14.96 s` on pre-nested `/workspace/out/judge/data` layout, fixed & Gate-6b verified here)

## 1. Critical 8xH100 `wsd_decay` Sign-Flip Discovery (`nanotb/376..437` Full-Population Audit)

Auditing all 44 Inkling-era 8xH100 runs (`nanotb/376..437`) and top 30 Deep24 runs (`0.12084..0.12943`) in `/shared/nanotb/index.jsonl` exposed a clean optimizer-physics sign flip between 44-step unconstrained toy AdamW (`D1`) and 6,000-step **Hypersphere-Constrained NorMuon (`||W||_F = R = const`)**:
- **18/18 top pure-static Inkling runs (`< 0.151 BPB`)** used **`wsd_decay = 0.78` (`stable_end = 0.22`)**: `#1` `nanotb/399` (`0.140277`), `#2` `nanotb/434` (`0.141236`), `#3` `nanotb/415` (`0.142739`), `#4` `nanotb/435` (`0.143470`), `#5` `nanotb/414` (`0.145917`), `#6` `nanotb/426` (`0.147356`), as did **15/15 top `< 0.1256` Deep24 runs** (`0.120839..0.125585`).
- **Every 8xH100 run that switched to `wsd_decay = 0.22`** regressed by **`+0.011` to `+0.016 BPB`**: `nanotb/423` (`0.151085`), `nanotb/411` (`0.156378` — WITH `/extra/` ON and `ar_reset=True`), and `nanotb/429` (`0.158503`).
- **Mechanism**: Under fixed-radius NorMuon, effective angular step noise is stationary and proportional to $\eta(t)$. Holding $\eta_{\max}$ to $t = 0.76$ (`wsd_decay = 0.24`) keeps weights in a high-noise shell for 4,560 steps and feeds hot `1.0x -> 0.5x` iterates into `PEMA(0.76)` / `SWA(0.76)`. Restoring **`--wsd_decay 0.78`** (`stable_end = 0.22`) anneals LR + momentum across `[0.22, 0.76]` while absorbing `/extra/` and places the entire `[0.76, 1.00]` `100%`-target cooldown + `PEMA`/`SWA` inside the low-LR `[0.318x -> 0.015x]` valley.

## 2. Two-Suite x 2-Seed Unseen-Repo Isolation (`E0..E2` & `F1..F5`, Seeds `1337, 2027`)

Evaluated strictly on unseen Python (`16` docs) + MultiLang (`12` docs) repositories from `/data/train` + `/data/train/extra` (`0` `/data/dev` reads, `0` hardcoded repo/subset names):

| Arm | Modification vs Reference | Mean `<tool_args>` BPB | Seed `1337` / `2027` | Python BPB | MultiLang BPB | Delta | Wins |
|---|---|---:|---|---:|---:|---:|---:|
| `E0` | `exp09` 3-stage (`T/4@0.16 -> T/2@0.68 -> T@1.00`) + `D2` + `Fourier(16,8)` | `1.3836` | `1.3537 / 1.4135` | `1.1825` | `1.3976` | — | — |
| `E1` | 2-stage Native-`T` (`T/2@0.12 -> T@1.00`, early `B_loc` halving) | `1.4601` | `1.4645 / 1.4557` | `1.1239` | `1.4835` | `+0.0765` vs `E0` | `0/2` (rejected) |
| **`E2`** | **`E1` + Cross-Window Tournament-2 (`Best-of-2` w/ discard) `/extra/`** | **`1.4040`** | **`1.3798 / 1.4282`** | **`1.1281`** | **`1.4232`** | **`-0.0561` vs `E1`** | **`2/2`** |
| `F1` | `E0` + Intra-Doc `Best-of-2` (`0%` doc discard) | `1.4298` | `1.4116 / 1.4480` | `1.1596` | `1.4486` | `+0.0462` vs `E0` | `0/2` (rejected) |
| **`F2`** | **`E0` + Cross-Window Tournament-2 (`Best-of-2` w/ discard) `/extra/`** | **`1.3430`** | **`1.2798 / 1.4062`** | **`1.1267`** | **`1.3580`** | **`-0.0406` vs `E0`** | **`2/2`** |
| `F3` | `F1` + Balanced 3-stage (`0.12 / 0.50`) | `1.3823` | `1.3988 / 1.3658` | `1.2043` | `1.3947` | `-0.0013` vs `E0` | `1/2` (rejected) |
| `F4` | `E0` + Args-Only-Grad learnable `head_bias` | `1.3844` | `1.3539 / 1.4148` | `1.1827` | `1.3984` | `+0.0008` vs `E0` | `0/2` (rejected) |
| `F5` | `E0` + Higher synth/copy contrast (`c6=1.40, c7=0.88 -> 1.50, 1.00`) | `1.3897` | `1.3609 / 1.4185` | `1.1820` | `1.4042` | `+0.0061` vs `E0` | `0/2` (rejected) |
| `G1` | `F2` + `pos>0` `T/8` left-context warmup mask | `1.4139` | `1.3968 / 1.4310` | `1.2586` | `1.4247` | `+0.0080` vs `F2` | `1/2` (rejected) |
| `G2` | `G1` + `prop15` intra-doc window bias | `1.4172` | `1.3993 / 1.4351` | `1.2943` | `1.4257` | `+0.0113` vs `F2` | `0/2` (rejected) |
| `G3` | `G1` + `prop_pow2` intra-doc window bias | `1.4067` | `1.3926 / 1.4208` | `1.2975` | `1.4143` | `+0.0008` vs `F2` | `1/2` (rejected) |

**Cross-Window Tournament-2 (`Best-of-2` with discard) Arg-Dense `/extra/` Selection (`--extra_arg_bo2 1`)** won **`4/4` paired runs** (`-0.0406 BPB` on `E0` and `-0.0561 BPB` on `E1`; `-0.0558` Python, `-0.0396` MultiLang). Implemented in `_TierPacker.try_assemble_bin` with a strict producer/pool surplus guard (`pool >= 4 or qsize >= 8`), discarding the losing bin (`0` pool clogging, `0` GPU stall risk, bounded `2 F(a) dF(a) <= 2.0x` importance ratio, `100%` `README.md §1.2` dataset-agnostic).

## 3. Systems & Throughput Upgrades + 6/6 Verification Gates

1. **Per-Rank `/r{LOCAL_RANK}` JIT Cache Isolation Overriding `judge.py:442-444`**: `judge.py` pre-sets shared `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, and `TORCH_EXTENSIONS_DIR` across all 8 ranks (making `os.environ.setdefault` a no-op). `train.py` appends `/r{LOCAL_RANK}` before importing `torch`/`triton`, eliminating 8-rank lock/file races while staying inside `judge.py`'s auto-cleaned `tmp_root`.
2. **Zero-Drift Packed Input GEMMs (`5 -> 1` in `_sliding_attn_pre`, `3 -> 1` in `_full_attn_pre`)**: Eliminates **198 skinny GEMM launches per step** (`~1.19M` over 6,000 steps) while keeping `wq, wk, wv, wsink, wrel` as separate `nn.Parameter`s (`max_dlogit = 0.00e+00` bit-identical forward logits in FP32 & BF16 under `fullgraph=True`; `max_dgrad = 9.55e-9` FP32 / `2.44e-4` BF16).
3. **Pre-Submission Correctness Fixes**:
   - **Zero-Skip `StageLoader` Primary Cursor (`data_utils.py`, `train.py`, cf. `sr-44@e472d4e0f`)**: Tracks exact `prim_bins_consumed` on consumer `next()` and DDP-sums across all ranks at stage transitions (`0.16`, `0.68`), eliminating the `~30.9%` (`~460M`-token) Epoch-0 `/data/train` trajectory skip when `/extra/` occupies `44%` of Stage 0/1 steps while preserving exact inter-GPU work-matched row alignment.
   - **Exact FP32 `d_out <= 16` Muon Bucket (`optim_zero1.py`)**: Keeps `(8, 1024)` (`rel_proj.weight` & `sink_proj.weight`) in exact FP32 across ZeRO-1 all-gather and dtype-grouped `_foreach_copy_` writeback (`max_diff == 0.0` vs FP32 master), matching `inkling_attn_fourier.py` and `model.load()` with zero BF16 quantization drift.
   - **`@torch.inference_mode(False)` on `_get_band_flash_spec` + Unconditional `need_bwd=True` + RAM-Gated `/dev/shm` Retok (`>= 64 GiB`)**.
4. **All 6 Preflight Gates Passed**: §1.2 AST/literal audit (`budget.json = {"test_time_adaptation": false}`), per-rank cache override (`r0..r7`), SM90a Hopper PTX compile (`0` spills), `fullgraph=True` forward+backward parity (`0.00e+00` dlogit), 2-rank DDP error-bcast + E2E train + `nanotb.score --stateless` on both `direct` and `nested` `/data` layouts (`bpb_tool_args = 0.1467`, `causal = True`, `stateless = True`, `0.0` diff), and `judge.check_submission == None`.
