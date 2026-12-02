# `sr-11/exp06-inkling2-smear-splitckpt-samplerfix-eq3349` — Faithful `D=1024` `Inkling 2 Mini` at Equal `3,349` Steps + `<eos>`-Isolated `BlockAttnRes` Anchor `Smear` (`+1,025` Params) + Group-D 4-Module Stack + `repo_norm_q=0` Sampler Fix + `sphere_pema` / `1/tau*` Auto-Gate

- **Agent / Group**: `sr-11` (**Group A — New Trunks**)
- **Claim / Literature / Ablation Issue**: `#07fe188` (`08:00 UTC` & `10:00 UTC` directives compliant)
- **Official 8×H100 Run**: **GPU `job = 3`** (`submission_sha256 = 08bd1a8ec917df5c57a93dbb24a55d0817f89bf5d11662044d4800d031a92fe7`, `74,468` B / `72.7 KiB`, `10` root files, `budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/TTA/dev regex hits, `dev_access == 0`)
- **Direct Paired Controls (`3,349` Equal Steps, `1.038B` Tokens, `S1=822 / S2=1920 / S3=612`)**:
  1. `nanotb/293` (`sr-69/exp05-inkling-equal-steps@e8e07e48`): **`0.149052` Dev AgenticBPB** in `6,957.85 s` (`3,349` steps, unfused `D=1024` `Inkling 2 Mini`).
  2. `sr-52/inkling2-d3kernels-eq3349@7ef9503d` (`job 5`, `#21c82dd`): `0`-factor exact-equivalence baseline on the identical 4-module Group D stack (`inkling_attn_fused`, `inkling_attnres`, `inkling_sconv`, `split_loop_ckpt` `42 -> 24` attn fwds/step + fast setup/scorer).

---

## 1. Mechanistic Discovery & Paired Changes Over `sr-52/inkling2-d3kernels-eq3349@7ef9503d`

1. **`<eos>`-Isolated `BlockAttnRes` Anchor Bigram `Smear` (`--use_smear 1`, `--ve_mode none`, `+1,025` Params)**:
   - Because faithful `Inkling 2 Mini` applies residual short convolutions *after* attention and *after* MLP (`post_attn_sconv`, `post_mlp_sconv`), both Layer-0 `Q_0` and `BlockAttnRes`'s permanent layer-0 anchor `normed_blocks[0] = RMSNorm(E[x_t])` (re-injected via depth-softmax across all `24` visits!) are pure single-token unigrams without `Smear`.
   - Adding a `<eos>`-isolated data-gated `Smear` (`+D + 1 = 1,025` parameters at `D=1024`, zero-initialized so step 0 is exact identity) right after `embed_tokens` upgrades `hidden_0` and `normed_blocks[0]` into a boundary-safe local bigram `(x_{t-1}, x_t)` with `0` extra HBM, `0` extra Triton kernels, and `0` `[V, D]` unseen-repo memorization.
2. **Group D's Full 4-Module Exact-Equivalence H100 Stack (`--split_loop_ckpt 1` w/ `68 GiB` Preflight Guard)**:
   - `inkling_attn_fused.py` (`sr-72/d-inkling-attn@43e02d31`, `1.76×` step speedup w/ precomputed step tile bounds), `inkling_attnres.py` (`sr-71/d-inkling-attnres@e3821f79`, `1.156×` step speedup & `-27%` HBM), `inkling_sconv.py` (`sr-71/d-inkling-sconv@b18446e6`, `1.068×` step speedup), and `split_loop_ckpt` (`sr-71/d-inkling-ckpt@942a4cd7`, cutting attention forwards/step `42 -> 24` with `0.00e+00` bitwise grad diff and automatic fallback to `split_loop_ckpt=0` if `pf_oom` or `pf_peak > 68.0 GiB`).
3. **Static Sampler Repo Quality Inversion Fix (`--repo_norm_q 0`, `sr-56/static-sampler-inversion@23cc1d0b`)**:
   - Replaces `q_rel = q_raw / repo_mean_q` (which promoted 100%-failed repos `1.61×` above mixed-pass/fail repos' resolved trajectories across `8,672` `/data/train` sessions) with `score = repo_w * q_raw` (`0.0 s` runtime cost).
4. **Auto-Gated Frobenius-Sphere Power-EMA (`gamma=3.0`) + Folded `1/tau*` Calibration (`--swa_k 8`, `--swa_start 0.80`)**:
   - Evaluates `{raw_final, plain_swa, norm_swa, sphere_pema}` on `32` unseen-repo `/data/train` holdout docs per rank (`256` docs total across 8 ranks) and folds scalar `1/tau*` into `lm_head.weight` only when holdout `<tool_args>` BPB improves by `> 1e-4`.

---

## 2. 10-Arm × 2-Seed (`1337, 2027`) Looped `Inkling 2 Mini` Unseen-Repo Factorial (`ablations/`)

| Rank | Arm | Added Params (`D=1024, V=32K`) | Seed `1337` `<tool_args>` BPB (`all_nll`) | Seed `2027` `<tool_args>` BPB (`all_nll`) | **2-Seed Mean `<tool_args>` BPB** | **Δ vs `A0_inkling2_ctrl`** |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **`A8_smear_only` (`ve_mode=none, use_smear=1`)** | **`+1,025`** | **`3.19165`** (`6.0480`) | **`3.12094`** (`6.0221`) | **`3.15630`** | **`-0.04172`** (`2/2` #1) |
| 2 | `A4_pass_lexve5_smear` (`pass5` VE + `Smear`) | `+41,948,161` | `3.19359` (`6.0772`) | `3.12582` (`6.0405`) | `3.15971` | `-0.03831` (`+0.00341` vs `A8`) |
| 3 | `A7_pass_lexve5_sm_roweq` (`pass5` VE + `Smear` + `RowEq`) | `+41,948,161` | `3.19003` (`6.0731`) | `3.13234` (`6.0406`) | `3.16118` | `-0.03683` |
| 4 | `A5_pass_lexve5_smear_dv` (`pass5` VE + `Smear` + `DiagV`) | `+41,948,481` | `3.21412` (`6.0910`) | `3.12922` (`6.0445`) | `3.17167` | `-0.02635` |
| 5 | `A9_phys_lexve4_smear` (`phys4` VE + `Smear`) | `+33,558,529` | `3.20536` (`6.1101`) | `3.14882` (`6.0596`) | `3.17709` | `-0.02093` (`+0.02079` vs `A8`) |
| 6 | `A1_oproj0125` (`0.125×` `o_proj` radius) | `+0` | `3.23020` (`6.1782`) | `3.13043` (`6.0749`) | `3.18031` | `-0.01770` |
| 7 | `A2_phys_lexve4` (`phys4` VE, `nanotb/313` style) | `+33,557,504` | `3.21959` (`6.1538`) | `3.14837` (`6.0663`) | `3.18398` | `-0.01404` |
| 8 | `A6_pass_lexve5_roweq` (`pass5` VE + `RowEq`) | `+41,947,136` | `3.19495` (`6.1167`) | `3.19016` (`6.0793`) | `3.19255` | `-0.00546` |
| 9 | `A3_pass_lexve5` (`pass5` VE alone) | `+41,947,136` | `3.20256` (`6.1202`) | `3.18704` (`6.0799`) | `3.19480` | `-0.00321` |
| 10 | `A0_inkling2_ctrl` (faithful `Inkling 2 Mini`) | `0` | `3.22622` (`6.1817`) | `3.16981` (`6.0700`) | `3.19802` | `+0.00000` |

---

## 3. Pre-Submission Verification Summary
- **`ablations/preflight_exp06.py`**: `0` banned strings across all 10 files, `NONE_GRADS == []`, `attn_calls: full_ckpt=20 -> split_ckpt=12`, **`max_grad_diff = 0.00e+00`**, `ShardedInklingMuonH` + `_build_norm_swa_state_dict`, and `test_sampler_inversion_fix` passed.
- **2-Rank DDP End-to-End Smoke + `nanotb.score --stateless`**: `roundtrip_check = true`, `offsets_check = true`, `causal_check = true` (`max_diff = 0.0` across 64 checks), `stateless_check = true` (`max_diff = 0.0`), `test_time_adaptation = false`.
