# `[V2][130m] Stage 1-2 In-Place Dead-Span Loss-Weight Hygiene (`cat 9/10`, `0.0` RoPE Shift -> Unmasked Cooldown)`

Single-factor ablation on `/opt/start/mainline/v1_130m/` (`sr-68`, Group C: Scale and merge), porting `R07` (`nanotb/63`, `-0.00539` BPB) and `R18` (`nanotb/188 = 0.14347`, `/opt/start/recipes/29f5fe76ea24/train.py:1078-1109, 2396-2397`) onto `v1_130m`.

## Single Change vs `v1_130m`
- **`data_prep.py` (`ToolArgsTokenTagger.tag_session_slice`)**: after promoting all rare (`occ_u <= 24`) hindsight copy-source tokens to `cat == 8` (`w_src = 0.42`), marks in-place **only** non-antecedent dead spans in `cats` (`uint8`):
  - `cat == 9`: non-`cat 8` interior (`[r0 + 1024 : r1 - 1024)`) of `> 3,072`-token `<tool_response>` observation dumps (preserving head `1,024` tokens, tail `1,024` tokens, and `100%` of `cat == 8` `copy_src` tokens; `~9.77%` of all extra-source tokens / `~5.58%` of primary `/data/train` tokens).
  - `cat == 10`: non-`cat 8` runaway `<think>` tails (`> 2,560` tokens) and 8-gram repetition loops (`lag <= 512`, preserving `100%` of `cat == 8` `copy_src` tokens).
- **`train.py` (`run_step`)**: masks `cat 9` and `cat 10` (`hyg_unmask = 0.0`) over `t_frac in [0.00, 0.75]`, linearly ramps `hyg_unmask: 0.0 -> 1.0` over `t_frac in [0.75, 0.85]` (midpoint `0.80`, aligned with `p_cal` lock-in at `0.85`), and keeps **`100%` unmasked exact `v1_130m` loss weights** (`cat 9 -> w_dead[0]`, `cat 10 -> w_dead[3]`) across `[0.85, 1.00]`.
- **Zero stream/RoPE perturbation**: `custom_tok.json`, `src_*.u16`, `src_*.offs.npy`, `FracInklingStream`, `InklingLoader`, `175,656` sessions, `stream.tokens` (`6,309,744,017` on `seed 0`, `6,284,799,836` on `seed 1`), `total_steps` (`12,034` on `seed 0`, `11,987` on `seed 1`), RoPE/sconv causal distances, and GPU `step_ms` are **100% identical** to `v1_130m`.
