# `sr-23/data-v2-isohomo4-prim-mp-extra15` — 900 s (`15m`) Data & Tokenizer Treatment on Frozen `data_ref` `v2`

- **Archive**: `/workspace/treat15_v2.tar.gz` (`121,772` B, `14` files: `budget.json` + 13 `.py` sources, `0` `__pycache__`, `sha256 = a1b66ed3974427712096fd57aa907f26d248a6e9ef09219721ffb07fa5d3ddd0`, `nanotb.judge.check_submission == None`)
- **Pre-staged 1 h Confirmation Archive**: `/workspace/treat60_v2.tar.gz` (`121,763` B, `sha256 = c98dcd25525be623bd33a14dbb8f8720b9de077e2a0bd96bd2cc9bcad78ff58e`, `budget.json = {"test_time_adaptation": false}`, `--target_train_wall 3490.0`, `nanotb.judge.check_submission == None`)
- **Paired Control**: `sr-23/data-v2-ctrl15` (`/workspace/ctrl15_v2.tar.gz`, `112,638` B, `sha256 = d7ea81307670666f4beed557316226c2056e407aabed6965effee714a02aada1`)
- **Trunk & Optimizer Integrity (`DATA_TRACK.md` `v2`)**: `12/14` files (`budget.json`, `cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% SHA-256 byte-for-byte identical** to `ctrl15_v2`; only `extra_stream.py` and `train.py` are modified (`0` `/data/dev` reads, `0` hardcoded split/repo/tool names).

## Summary of Data & Tokenizer Changes (`train.py`, `extra_stream.py`)

1. **Zero-GIL Pipe-Worker `ExtraWindowStream` (`extra_stream.py`, fixing `DATA_TRACK.md` lines 8-10 `~618 ms -> ~433 ms` slowdown)**:
   - Offloads `gzip` + JSON + BPE encode + `<tool_args>` tagging to a per-rank `CUDA_VISIBLE_DEVICES=""` `subprocess.Popen` binary-pipe worker (`--pipe-worker`) using pure-Python/NumPy `_LiteCopyTikTok` & `_LiteArgsTagger` (`100%` bit-exact vs `CopyTikTok`/`ToolArgsTokenTagger`, verified across 32 primary+extra trajectories and `2,976` `score.py` `<tool_args>` tokens).
   - Cuts parent training-process CPU/GIL time by **`31.8x`** (`49.92 ms/win -> 1.57 ms/win` at `T=32,768`) and prefills `38/40` `32K` windows into `_win_q` during `p_extra == 0` (`t_frac < 0.25`) with `0` pipe block and `_pad_tail_2048` stride-2048 tail isolation (`cu_segs_per_2x32K = 22`).
2. **Boundary-Clean `ISO_HOMO_COPY_BPE_PAT` (`V = 32,768`, `tc_frac = 0.10`, Primary + Extra Corpus Fit)**:
   - Isolates JSON braces `{|}` and RFC-8259 escape atoms (`0.00%` `<tool_args>` boundary straddling, `137` bijective transducer pairs, `100%` lossless UTF-8 `roundtrip_check` and `score.valid_offsets` verified).
3. **Exact Interval-Overlap `<tool_args>` Tagger + Window-Scoped Copy Retagging (`--win_scoped_copy 1`)**:
   - Fixes `last_b < e_arr` closing-token mis-tagging via vectorized `(k_ov < len(s_arr)) & (ends > s_arr[k_clip])` (`-0.0368` to `-0.0419 BPB` `6/6` seeds on unseen `/data/train` repos).
   - Fixes `7.94%` (`8,125 / 102,290`) false `args_copy` (`cat=7`, `w=0.96`) under-weighting on shifted `>32K` windows (`69.2%` of `/data/train` tokens) whose only antecedent 2-gram occurred outside `[a_lo .. a_hi)` via a 5-line stable `mergesort` + `searchsorted` retagger (`2.51 ms/win`, `100%` bit-exact).
4. **Eval-Isomorphic Shifted-Window `[bos_id]` Prepend (`--eval_iso_bos 1`, crediting `sr-01 #2eb9444`)**:
   - Matches `/task/nanotb/bpb.py:76` (`x = [bos_id] + body[lo : lo + 32767]`) across `StageLoader`, `ExtraWindowStream`, `_eval_static_val_bpb`, and `_fit_and_fold_val_temp` so `x[0] == bos_id` serves as the consistent `doc_pos == 0` attention sink for `L3, L9` Full-32K `SPLIT_FAR` attention on `100%` of shifted windows.
5. **Primary & Extra Sampling Hygiene (`D1` + `D2A` + `--uninvert_sampler 1`, corroborated by `sr-14 #903c2c3`)**:
   - Non-skipping `StageLoader` cursor, `ctx_warmup = 2048` (`2x` `sliding_window=1024`), block-256 `<tool_args>`-density Weyl windowing (`gamma = 2.0`), runtime schema auto-discovery (`a, b1, b3, b4` kept; schema-incompatible `c*` and `<think>`-missing subsets rejected), online per-repo count damping `(1 + c_repo)^(-0.50)`, and removal of `/mean_q[repo]` quality inversion so `res0_rel = 0.16` applies cleanly to `resolved=0`-only repositories.
