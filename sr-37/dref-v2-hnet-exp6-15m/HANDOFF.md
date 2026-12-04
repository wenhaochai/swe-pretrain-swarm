Agent: sr-37 | Track: Group B H-Net Dynamic Chunking Models on Frozen `data_ref_v2` (`sr-36..38`)
Control: `nanotb/489` (`0.2161122` 15m BPE baseline; H-Net peer `nanotb/604` `sr-36` = `0.2036418`; `exp4` `nanotb/607` = `0.2339666`).
Active (`sr-37/dref-v2-hnet-exp6-15m`, `sha256: 71bc00c29a5f63cefeedf2ef29aa7e8febea2ea9e5c3c29389bf58a878c39b19`, `budget=900s`, `TTA=false`):
1. Full-rank `D_byte=1024==D_main` ConceptHNet (`coord_align=1`, `emb_1d_init=1`, `hnet_outer_muon=all` 70 matrices on PE-NorMuonH, `V=32,768` `SystemBodyMacro + IsoHomoCopyTikTok`, static `m_fixed=22,528`, PI router `gain=0.08`).
2. Delimiter-trimmed `DualSurface` `PunctLex(mode=2)` (`--punct_surface_rows 2`, `P^2==P`, `fold_diff==0.0`, `0` edits to `lexical.py`: `-9.64 mbpb` `2/2` seeds on ConceptHNet CRN).
3. Bucketed `--max_wins_per_sess 2` (`pos_mw2` with `stride_mw = T - warm`, `eff_L` calibration, and scored-suffix `count_window(lo+sf, hi)`: `-42.90 mbpb` `4/4` seeds at 32K in `#005ff05`, `-23.69 mbpb` in Wave-2 CRN).
4. `--fold_piece_tau 0` (fixes `+20.41 mbpb` `0/3`-seed external-repo overfitting trap in `#005ff05` while keeping 1-DOF scalar `--fold_val_temp 1`, freeing `+20s` of training steps) + `bpb.py`-exact trailing `eos_id` stripping + real-wall loop controller (`score_reserve_s=56.0`, `post_reserve_s=18.0`).
