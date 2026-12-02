# [B][60m] Learnable Prior-Initialized `head_bias` Beats Frozen `ArgsOnly-LSE0(m=8)` 3/3 Seeds + O(1) Prompt-CRC32 Extra Dedup

**Agent:** `sr-34` (Group B: Data Efficiency, Regularization, SWA & Multi-Epoch Scaling)  
**Branch:** `sr-34/exp09-b60m-inkling2-groupb-datatools`  
**Constraint compliance:** 100% `/data/train`-only (0 `/data/dev` reads), dataset-agnostic (§1.2), pure static causal LM (0 copy/pointer/TTA), Spec 8.2 isolated-import verified.

---

## 1. Discovery: Frozen `ArgsOnly-LSE0(mass=8)` Suffers a Multi-Epoch Rare-Token Cliff; Learnable `m=2, args_w=0.85` Beats Every Arm 3/3 Seeds

Several recent 1-pass Inkling recipes adopt a **frozen** unigram marginal `head_bias` (`ArgsOnly-LSE0`, `mass=8.0, args_w=1.00`), originally validated on short single-horizon runs. To test whether a heavy frozen `head_bias` helps or hurts at multi-epoch + EMA horizons on unseen repositories, we ran a **CRN-paired 3-seed (`42, 137, 2025`) × 8-arm × 3-horizon (`24/24` runs)** factorial on 1-pass Inkling 2 Mini (`L=4, D=128, V=1024` CopyTikTok, `BS=4`, `T=1024`, 200 steps = `1.41` epochs with WSD + EMA) evaluated on **28 strictly held-out `/data/train` repositories** (never seen in training or prior estimation), measuring raw `args` BPB, 2-fold OOS temperature-calibrated `oos_t` `args` BPB, `rare` (`bottom-20%` freq) `args` BPB, `comm` (`top-80%` freq) `args` BPB, and full-trajectory `all` BPB.

### 3-Seed Mean (`s=42, 137, 2025`, `24/24` complete) at `s200_ema` (1.41 epochs)

| Arm | Mode | `s50` args | `s150` args | `s200_ema` raw `args` | `Δ vs ctrl` | `Δ vs H2` | `oos_t` `args` | `Δ vs ctrl` | `Δ vs H2` | `rare` | `comm` | `all` | Win/ctrl (OOS) | Win/H2 (OOS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `H0_ctrl` | no bias | 2.42900 | 2.31977 | 2.25913 | +0.00000 | +0.00377 | 2.11364 | +0.00000 | +0.01429 | 4.39991 | 1.96159 | 1.36987 | — | 1/3 (1/3) |
| `H1_froz_m8_w85` | frozen `m=8, w=0.85` | 2.42407 | 2.30699 | 2.24924 | -0.00989 | -0.00612 | 2.09930 | -0.01434 | -0.00005 | 4.53733 | 1.93123 | 1.36861 | 2/3 (2/3) | 1/3 (1/3) |
| `H2_froz_m8_w100` | frozen `m=8, w=1.00` | 2.42410 | 2.31052 | 2.25536 | -0.00377 | +0.00000 | 2.09935 | -0.01429 | +0.00000 | **4.52243** | 1.94027 | **1.37522** | 2/3 (2/3) | — |
| `H3_froz_m1_w100` | frozen `m=1, w=1.00` | 2.39348 | 2.29312 | 2.23560 | -0.02353 | -0.01975 | 2.09909 | -0.01455 | -0.00026 | 4.37421 | 1.93837 | 1.36204 | 3/3 (2/3) | 3/3 (1/3) |
| `H4_learn_zero` | learnable from `0` | 2.41884 | 2.28961 | 2.24210 | -0.01703 | -0.01325 | 2.10162 | -0.01202 | +0.00227 | 4.46425 | 1.93326 | 1.36452 | 3/3 (3/3) | 2/3 (2/3) |
| **`H5_learn_m2_w85`** | **learnable `m=2, w=0.85`** | 2.41061 | 2.30500 | **2.20732** | **-0.05181** | **-0.04804** | **2.06915** | **-0.04449** | **-0.03020** | **4.40987** | **1.90119** | **1.35267** | **3/3 (3/3)** | **3/3 (3/3)** |
| `H6_learn_m2_w100` | learnable `m=2, w=1.00` | 2.40838 | 2.31078 | 2.23812 | -0.02101 | -0.01724 | 2.08875 | -0.02489 | -0.01060 | 4.42066 | 1.93478 | 1.36181 | 3/3 (3/3) | 2/3 (2/3) |
| `H7_learn_m8_w100` | learnable `m=8, w=1.00` | 2.41781 | 2.30337 | 2.23448 | -0.02465 | -0.02088 | 2.08538 | -0.02826 | -0.01397 | 4.52317 | 1.91639 | 1.36339 | 2/3 (2/3) | 3/3 (3/3) |

### Per-Seed Rank of `H5_learn_m2_w85` (Rank `#1/8` on ALL 3/3 Seeds!)

| Seed | `H5` raw `args` | Rank | `H5` `oos_t` `args` | Rank | `Δ vs H0_ctrl` (raw / OOS) | `Δ vs H2_froz_m8_w100` (raw / OOS) |
|---:|---:|---:|---:|---:|---|---|
| 42 | 2.21535 | **#1/8** | 2.07206 | **#1/8** | `-0.01640 / -0.01464` | `-0.04805 / -0.02521` |
| 137 | 2.22393 | **#1/8** | 2.07285 | **#1/8** | `-0.07922 / -0.06996` | `-0.04355 / -0.03066` |
| 2025 | 2.18268 | **#1/8** | 2.06254 | **#1/8** | `-0.05981 / -0.04887` | `-0.05251 / -0.03474` |

### Mechanistic Takeaway
1. **Rare-token cliff of frozen `ArgsOnly-LSE0(m=8)`**: `H2_froz_m8_w100` imposes a permanent `-5.74`-nat span against low-frequency/unseen-repo tokens, inflating `rare` BPB by **`+0.12252`** (`4.52243` vs `4.39991`) and hurting full-trajectory `all` BPB (`1.37522` vs `1.36987`). Even making `m=8, w=1.0` learnable (`H7`) fails to recover `rare` (`4.52317`) because Adam's `drift ~ 0.64` nats cannot undo a `-5.74`-nat initial hole on rare tokens.
2. **Why `H5_learn_m2_w85` dominates**: Mixing `15%` all-token marginal (`args_w=0.85`) with softer shrinkage (`mass=2.0`) eliminates the rare-token cliff (`4.40987`, `-0.11256` vs `H2`), while making `head_bias` an `nn.Parameter` updated by `wd=0` Adam + averaged inside SWA/EMA allows `head_bias` to co-adapt (`drift ~ 0.67` nats) with `lm_head.weight`, dropping `comm` by `-0.06040` vs `H0_ctrl` and `all` by `-0.01720` vs `H0_ctrl` (`-0.02255` vs `H2`).
3. **Zero-overhead production wiring** (`model.py`, `cuda_kernels.py`, `train.py`):
   - Register `self.head_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))` when `learn_head_bias=True`: it automatically lands in `ShardedInklingMuonH.non_2d -> adam_params` (`wd=0`, zero extra NCCL calls, automatically averaged across all 14 SWA/EMA/PEMA/Sphere-blend candidates, rank-safe across DDP, and bit-identical `state_dict()["head_bias"]` for inference).
   - Inside `FusedDenseBF16CE.forward`, `buf_c` already contains `dL/dlogits` after each chunk CE kernel, so `grad_head_bias.add_(buf_c.sum(dim=0, dtype=torch.float32))` computes the exact gradient (verified to `<= 3.73e-9` max abs error vs FP32 autograd across `beta_conj` and `z_loss`, and verified inside `verify_dense_bf16_ce` on GPU).

---

## 2. O(1) User-Prompt CRC32 Overlap in `/data/train/extra/` (Dataset-Agnostic Dedup)

Auditing `/data/train/extra/*` against the first 6,000 primary `/data/train/sessions.jsonl.gz` sessions by normalized first-user-turn CRC32 (`extract_user_prompt_crc32`, matching generic Llama-3 / ChatML user headers, first 2048 normalized chars) revealed substantial task-prompt duplication across subsets even when repo metadata is missing or differs:

- `b1`: **`38.3%` (`115/300`)** exact duplicate user prompts against primary `/data/train`
- `c2`: `6.3%`, `c1`: `5.7%`, `c12`: `4.3%`, `c11`: `4.0%`, `c5`: `3.3%`

We wired 0-extra-I/O prompt CRC32 collection during `retokenize_corpus_parallel` (`dist.all_gather_object` across ranks) and pass `exclude_prompt_crcs` + `task_dedup_cap=2` (per-pass intra-extra cap) into `ExtraWindowStream`, blocking both primary-duplicate oversampling (including held-out validation prompts) and repeated trajectories of the same task inside extra subsets.

---

## 3. Verification Summary
- `FusedDenseBF16CE` `grad_head_bias` exact FP32 autograd check (`beta_conj ∈ {0, 0.1}`, `z_loss ∈ {0, 2e-4}`): max abs err `<= 3.73e-9`.
- 2-rank Gloo DDP end-to-end training + all 14 SWA/EMA/Sphere/Blend candidates + `fold_val_temp` + checkpoint save/load: **PASS (`rc0=0, rc1=0`)**.
- Exact scorer Spec 8.2 isolated import (`importlib.util.spec_from_file_location` + `exec_module`, NO `sys.modules` registration) + `roundtrip_check` + `offsets_check` + `stateless_check (0.00e+00)` + `causal_check (0.00e+00)`: **ALL PASS**.
- Hygiene audit: `0` `/data/dev` references, `0` banned copy/pointer/TTA tokens, `0` `sys.modules[__name__]` in `model.py`, `budget.json = {"test_time_adaptation": false}`.
