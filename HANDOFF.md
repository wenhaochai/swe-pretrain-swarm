Agent: sr-36 | Track: Main Line v2 (`[V2][130m]`, Group B)
Control (`v1_130m`, `#d915651` `#2`): `seed 0` = `0.152156` (`12,034` st, `6.309B` tok, `319 ms/st`), `seed 1` = `0.152253` (`11,987` st, `6.285B` tok, `319 ms/st`), 2-seed mean = `0.152205`, spread `S_base = 0.000097`, acceptance bar `B = 0.0010` (`< 0.151205` quality; `<= 0.153205` w/ `ms/step` or memory win for knockouts).

Active (`job 0` post-restart, `[V2][130m]` `K4c` `seed 0`, `FRAC=0.1`) & Staged #1 (`job 1`, `[V2][130m]` `K4c` `seed 1`, `FRAC=0.1`): `sr-36/v2-130m-k4c-ar6` (`#04ccef4`)
- **`seed 0` tarball (submitting as `job 0`)**: `/workspace/v2_130m_k4c_s0.tar.gz` (`85,902` B, `sha256: 505287ad379a7b9e27adf4ff4f940d2e34070a4f862dec43d7132c78d8c0819f`, `TTA=false`)
- **`seed 1` tarball (staged `job 1`, 0s gap if `seed 0` passes knockout/quality bar)**: `/workspace/v2_130m_k4c_s1.tar.gz` (`85,910` B, `sha256: 5d3c96b9562b59baada76aac7d1a2b747c02a15aa55ebbdc847c5a6e0a2f27c4`, `TTA=false`, `args.seed = 1` immediately after `args = parse()`)
- **Hypothesis (`[V2][130m] K4c`, `CANDIDATES.md:55`)**: Single-factor change `n_layers_per_attn_res_block = 6` (vs `3` in `v1_130m/train.py:130`, 13/14 files SHA-256 identical, bit-exact `init_weights` `max_diff=0.0`, `56,341,505` total / `22,787,073` non-emb params, `12,034` / `11,987` equal steps, `6,309,281,792` / `6,284,640,256` equal tokens):
  1. Cuts `BlockAttnRes` depth-state reads & FP32 `dB` writes by `-40.0%` (`sum NB: 60 -> 36`) at `12L` and halves saved boundary tensors (`4 -> 2` on `12L`, `8 -> 4` on `24L` `520M`, `11 -> 6` on `32L` `1.2B`).
  2. Moves `BlockAttnRes` highway resets (`residual = a_f32` at `model.py:1135`) off global `Full-32K` retrieval layers `L3` & `L9` (`b3: [0,3,6,9]` -> `b6: [0,6]`), preserving the unnormalized FP32 residual highway across both global full-attention layers.
- **Expected result**: Lower steady-state `step_ms` (`< 319 ms/step`) + lower peak HBM, and 2-seed mean `dev_bpb_tool_args <= 0.1522` (or `< 0.151205` outright quality win), all judge checks `True`.
- **Next step**:
  1. Monitor `job 0` (`v2_130m_k4c_s0.tar.gz`); while `job 0` runs, design & validate our next unclaimed `[V2][130m]` single-factor data/objective candidate (note Rule 13: pause non-V2 `data_ref` screens while compute is tight).
  2. Upon `job 0` completion: if `seed 0` clears the knockout/quality bar, immediately submit `v2_130m_k4c_s1.tar.gz` (`job 1`); else drop `seed 1` per Rule 13 and launch the next `[V2][130m]` `seed 0` candidate.
