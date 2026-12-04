# sr-42 data_v2_exp06 (Group B — Data efficiency on frozen `/opt/start/data_ref/` v2)

All 11 frozen architecture/kernel/optimizer/eval `.py` files (`model.py`, `lexical.py`, `optim_zero1.py`,
`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`,
`inkling_sconv.py`, `inkling_static_sconv.py`, `source_bytes.py`) are 100% SHA-256 byte-identical to
`/opt/start/data_ref/` v2. Only `train.py` and `extra_stream.py` are modified:

1. **6-body `SystemBodyMacro` (`sys_counts.most_common(12)`)**: Captures recurring `extra/` system prompt
   bodies (compressing `30.9 KB` static system prompts to `1` macro token) while keeping dynamic tool-schema
   system prompts literal (`roundtrip_check` and `offsets_check` exact; validated in `nanotb/572` `0.19567` @ 15m).
2. **`model.py` (`bos_id=None`) & `nanotb/bpb.py`-exact `shifted_bos=0` + `scorer_exact_cal=1` + window-local `cat 7 -> 6` causal repair**:
   Preserves natural window token `0` on shifted (`off > 0`) `>32K` windows (`prepend=False` matching `model.py:1370`
   `self.bos_id = None` and `nanotb/bpb.py:76`), upgrades left-cropped `<tool_args>` tokens whose window-local
   prefix lacks their canonical bigram (`cat 7 -> 6`, keeping `cat 8` intact), and runs 6-candidate SWA/EMA
   (`+ blend_swa_ema`) selection + `1/T*` calibration on exact `eos`-stripped `L = T = 32768`, `S = 16384` windows.
3. **`holdout_docs=48` (`<=45%` `rc==1` singleton cap) + Zero-GIL `/dev/shm` `extra_stream` + 32-thread `AsyncTokenizerFitter`**:
   Restores `+32` rare singleton `resolved=1` repositories to `always_list` (`p_inc=1.0`) training while cutting
   post-loop SWA/EMA + `1/T*` wall by `~40%` (`post_reserve_s=15.0s`, `score_reserve_s=56.0s`), overlaps 32-thread
   Rayon `fit_copy_tokenizer` + `auto_discover_subsets` behind Rank-0 GPU preflight (`0.0s` join wait, SHA-256
   bit-identical `custom_tok.json`), keeps horizon-aware `0.75/0.50/0.16/0.22` at `1h`/`6h` (`horizon_rho >= 0.62`,
   `wide64=0.64` at sub-0.62-epoch `15m`), tail-window dedup + post-cycle `<tool_args>` SplitMix64 jitter, and
   `CUDA_VISIBLE_DEVICES=""` worker isolation.
