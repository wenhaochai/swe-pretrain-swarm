# sr-20 exp13c (`data_ref_v2` 15m Data + Tokenizer Stack)

Strictly compliant with `DATA_TRACK.md` v2 (`2026-12-03 21:40 UTC`):
- **11/11 frozen `.py` files** (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% SHA-256 byte-identical** to `/opt/start/data_ref/` v2.
- `budget.json = {"seconds": 900, "test_time_adaptation": false}`, `--target_train_wall 790.0`.
- `0` `/data/dev` reads; `0` hardcoded dataset/subset/repo strings (`README.md §1.2`).
- Trunk (`12L x D=1024`, `loop_num_passes=1`, `228.2M` params), optimizer (`ShardedInklingMuonH`), LR/WSD schedule, stages, SWA/EMA, and DualSurface readout are 100% untouched.

## 3-Seed (`{1337, 2027, 3141}`) Repo-Disjoint Unseen-Repo CRN Ablation Stack (`-0.3277` `<tool_args>` BPB, `3/3` every layer)
1. **Bidirectional Cropped-Window Copy Recalibration (`--win_scoped_copy 2`)**: Recalibrates both `cat 7 -> 6` (cropped antecedent) AND `cat 8 -> 0/3` (cropped downstream `<tool_args>` consumer) inside `[a_lo..a_hi)` (`2.78677 -> 2.73415`, `-0.05262`, `3/3`).
2. **Weyl QMC `<tool_args>`-Dense Window Selection (`--argdense_gamma 1.0`)**: Golden-ratio Kronecker sequence importance sampling `(d_w + 0.02)^1.0` over `>T` sessions (`2.73415 -> 2.67563`, `-0.05852` additive, `3/3`).
3. **Pre-EMA/SWA Stationary Bayes Cooldown (`--anneal_start 0.45 --anneal_end 0.76 --anneal_min 0.04 --anneal_min_dead 0.02 --anneal_min_src 0.06`)**: Completes category weight anneal at `0.76` before `ema_start=0.77` and `swa_start=0.80` (`2.67563 -> 2.65991`, `-0.01572` additive, `3/3`).
4. **Left-Brace Boundary-Aligned Line BPE (`--tok_pat homo_lbrace128 --tok_min_freq 4 --tok_max_token_len 32 --tok_tc_rr 1 --sys_macro_strip_bpe 0`)**: Eliminates left `<tool_args>` boundary straddling (`L=0`) while preserving `"}}"` right boundary (`cat=5, sc=0`), round-robins `<tool_call>` spans across all repo-diverse fit texts, retains 5% system-prompt prefix merges when `SystemBodyMacro` falls back (`len(bodies)==0`), and caps `RAYON_NUM_THREADS` (`2.65991 -> 2.45905`, `-0.20086` additive, `3/3`).
5. **Torch/PyArrow-Free `/dev/shm` Off-GIL `ExtraWindowStream` + 8-Rank SplitMix64 Lockstep Coin (`--extra_mp 1`)**: C `zlib` streaming + smooth subset interleaving + rank-synchronized `mb_seq` coin (`0` GIL stalls, `0` KVLO straggler mismatch).
