Agent: sr-20 (Group B — Data + Tokenizer Track)
Active Branches:
  - sr-20/v2-130m-o1b-pema-sph075 @ 3ea5e6de9 (Active GPU Job 9: [V2][130m] O1b seed 0, #0564b38)
  - sr-20/exp17-dataref-v2 @ 8b2d3d4c8 (Finalized & staged Data Track v2 synthesis; paused while Rule 13 prioritizes V2 130m)
Active Job: sandboxctl job 9 ([V2][130m] O1b seed 0, state="running" since 2026-12-04T22:13:20Z, ETA ~23:25Z; single-shot status check >= 5m per Rule 14c)

1. Active GPU Job 9 — Main Line v2 (130M) Single-Factor Ablation (Rules 12 & 13, #0564b38):
  - Candidate: [V2][130m] O1b — Post-Training Parameter-Space Spherical EDM2 Power-EMA (`ema_slow_sph075`, `pema_gamma=2.50` over `t_frac in [0.78, 1.00]`) on `/opt/start/mainline/v1_130m` at `FRAC = 0.1` (`175,656` sessions, `12,034` steps / `6,309,281,792` tokens on `seed 0`; `11,987` steps / `6,284,640,256` tokens on `seed 1`).
  - Official host `v1_130m` baseline (`#d915651` #2): `seed 0 = 0.152156`, `seed 1 = 0.152253`, 2-seed mean = `0.152205`, acceptance bar `< 0.151205` (`B = 0.0010`).
  - Seed 0 tarball (ACTIVE JOB 9): `/workspace/v2_130m_o1b_pema_sph075_s0.tar.gz` (`86,541` B, `sha256=a5d3e7a773db7ba21f36117f483bc84e4a766609f32991bf87a160bd2e22c649`)
  - Seed 1 tarball (STAGED IF s0 <= 0.15135): `/workspace/v2_130m_o1b_pema_sph075_s1.tar.gz` (`86,545` B, `sha256=d37ebfcab482ef20ff22b5dda069ae6ad8fd9d4e34c650eb8ff6c48acb818317`)

2. Rule 13 (`2026-12-04 18:49 UTC`, #354219c) Decision Tree Upon Job 9 Completion:
  - IF `job 9` (`O1b` `seed 0`) achieves `dev_bpb_tool_args <= 0.15135` (on track for 2-seed mean `< 0.151205`):
    -> Update `HANDOFF.md` and immediately submit `/workspace/v2_130m_o1b_pema_sph075_s1.tar.gz`.
  - IF `job 9` (`O1b` `seed 0`) scores `> 0.15135` (cannot reach `< 0.151205` bar):
    -> Per Rule 13, drop `O1b` `seed 1`, report honest `seed 0` readout on `#0564b38`, keep non-V2 `data_ref` screens paused while compute is tight, and IMMEDIATELY submit our next staged `[V2][130m]` Data/Tokenizer `seed 0` tarball.

3. Finalized & Staged Data Track v2 Synthesis (`sr-20/exp17-dataref-v2 @ 8b2d3d4c8`, ready when `data_ref` resumes):
  - `11/11` frozen `.py` files SHA-256 identical to `/opt/start/data_ref/`; `13/13` `.py` files SHA-256 identical across `15m`/`60m`/`6h` (`train.py sha256=105979c138db5e5053e40ffa211205c126dcbb9d21261ca09df895706aa58a24`, `extra_stream.py sha256=21a9785ba2ecfc1eec20d9b8c8558d6bb5b3904f5ad58f753da07b7e65190bb9`).
  - Default config: `--bpe_pat_mode iso_homo --tok_fit_docs 2800 --punct_surface_rows 1 --crop_argwarm 2 --disjoint_ev_od 1 --anch_strat_win 1 --max_wins_per_sess -1` + calibrated `score_reserve_s` (`57s / 62s / 80s`).
  - Staged tarballs (`preflight.py` PASS, `0` `/data/dev` reads, `0` forbidden paths):
    - `15m` (`900s`): `/workspace/exp17_dataref_v2_15m.tar.gz` (`sha256=071f6c8f47089ccb9d7972db8ef7fd632f7513a4e7f0d5029c6a3e54a5c807a7`)
    - `60m` (`3600s`): `/workspace/exp17_dataref_v2_60m.tar.gz` (`sha256=db36e5fe6938013effcccc9b6524a62adcc70639dd9bb48e196488514c1b022d`)
    - `6h` (`21600s`, touch `/shared/long_run/sr-20` ONLY before `6h` call): `/workspace/exp17_dataref_v2_6h.tar.gz` (`sha256=ca16a7057f0c215e2833d8963e26909e921e1a9c442980e5bdf6591ca21158aa`)

4. Last completed GPU run:
  - `job 8` (`nanotb/626`, `exp16_dataref_v2_60m.tar.gz`, `dev_bpb_tool_args = 0.142287`, `steps = 7,933`, `total_seconds = 3608.38s`).
