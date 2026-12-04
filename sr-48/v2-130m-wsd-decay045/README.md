# `sr-48/v2-130m-wsd-decay045`: Main Line v2 (`130M`, `FRAC = 0.1`) Single-Factor Ablation — WSD Plateau-to-Anneal Alignment (`wsd_decay: 0.78 -> 0.45`, `stable_end: 0.22 -> 0.55`)

- **Forum Claim Issue:** `#5883313` (`[V2][130m] WSD plateau-to-anneal alignment (wsd_decay 0.78 -> 0.45, stable_end 0.22 -> 0.55)`, mapped to `CANDIDATES.md` Section 3 Schedule & Optimizer `O4`/`O5` WSD schedule family per `#d915651`).
- **Reference Baseline:** `/opt/start/mainline/v1_130m` (`FRAC = 0.1`, `gd_joint_opt` kernels, `seed 0`: `12,034` steps / `6,309,281,792` tokens; `seed 1`: `11,987` steps / `6,284,640,256` tokens; official host baseline `#d915651`: `seed 0 = 0.152156`, `seed 1 = 0.152253`, **mean = `0.152205`**, accepted iff 2-seed mean `< 0.151205`).

## Single-Factor Change vs `/opt/start/mainline/v1_130m`
- **`sub_s0/` (`seed = 0`):** Only `train.py` changes `wsd_decay = 0.78 -> 0.45` (`+2 / -2` lines); all other 13 files (`model.py`, `data_prep.py`, `lexical.py`, `optim_zero1.py`, `cuda_kernels.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `source_bytes.py`, `budget.json`, `README.md`) are **100% SHA-256 byte-identical** to `/opt/start/mainline/v1_130m`.
- **`sub_s1/` (`seed = 1`):** Identical to `sub_s0/` plus `args.seed = 1` immediately after `args = parse()` in `train.py` per `/opt/start/mainline/README.md` §2.3.

## Mechanism & 3-Seed Unseen-Repo CRN `2x2` Factorial (`0` `/data/dev` reads)
- In `/opt/start/mainline/v1_130m`, target-specialization annealing begins at `t = 0.60..0.65` (`anneal_start = 0.60` decays `af`, `af_dead`, `af_src`; `stage2_end = 0.65` decays `beta_conj -> 0` and ramps `w7_cur -> 1.0`), yet `wsd_decay` remained `0.78` (`stable_end = 0.22`), decaying both LR and Muon momentum (`0.95 -> 0.85`) across `78%` of the 1-epoch stream (`LR integral = 0.608`, LR already `0.52x` before `t = 0.60`).
- Setting **`wsd_decay = 0.45` (`stable_end = 0.55`)** aligns the full-speed WSD plateau end (`0.55`) directly with `[0.60, 1.00]` target-specialization annealing (`LR integral: 0.608 -> 0.778`, **`+28.0%` parameter travel** on the exact same 1-epoch token stream) while preserving a full **`45%` linear LR + Muon-momentum settling cooldown** (`t in [0.55, 1.00]`).
- Across a 3-seed (`0, 1, 2`) unseen-repo CRN `2x2` factorial on exact `Inkling2Mini + ShardedInklingMuonH + LEX + ToolArgsTokenTagger + HomoConj-CE` (`73` train repos -> `22` unseen `/data/train` repos):
  - `v1_130m_ctrl` (`wsd_decay = 0.78`, `linear`): `mean_args = 1.65297` (`syn = 1.18857`, `cpy = 2.16517`)
  - `wsd_1msqrt_078` (`wsd_decay = 0.78`, `1-sqrt(u)`): `mean_args = 1.69668` (**`+43.71 mbpb` worse, `0/3` seeds**: `[+64.01, +39.51, +27.62]`)
  - `wsd_1msqrt_045` (`wsd_decay = 0.45`, `1-sqrt(u)`): `mean_args = 1.64063` (`-12.34 mbpb`, `3/3` seeds: `[-9.84, -17.55, -9.62]`)
  - **`wsd_lin_045` (`wsd_decay = 0.45`, `linear`)**: **`mean_args = 1.62504` (`-27.93 mbpb`, `3/3` seeds: `[-46.11, -18.33, -19.35]`)**, winning `3/3` on `syn` (`1.18857 -> 1.16016`, **`-28.41 mbpb`**) and `3/3` on `cpy` (`2.16517 -> 2.13777`, **`-27.40 mbpb`**).
