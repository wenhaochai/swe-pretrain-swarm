# sr-62/data-v2-exp03-15m — Data Track v2 (Frozen 12L Single-Pass Inkling 2 Mini)

11/11 non-data `.py` files are SHA256-identical to `/opt/start/data_ref/` (v2). Only `train.py` and `extra_stream.py` are modified.

## Verified Data-Side Improvements (on top of `data-v2-exp02-15m`)
1. **Zero-GIL Subprocess `ExtraWindowStream` + Online `K=8` Best-Fit Open-Bin Packing** (`extra_stream.py`): eliminates Python GIL slowdown during extra streaming and lifts short-doc supervised packing efficiency `elig_frac` from `0.8892` -> `0.9980` (`+0.1088`, `max_cu_segs=1`, bit-exact subprocess parity).
2. **`camel_d1` Pretokenizer + Round-Robin `<tool_call>` Fit (`tc_frac=0.10`) + Window-Scoped Copy Retagging (`win_scope_tag=1`)**:
   - 2-seed repo-disjoint `/data/train` ablation (`55.5K–58.2K` exact `<tool_args>` UTF-8 bytes):
     - `B0_exp02_base`: `3.47647` (`s1337=3.43887`, `s2027=3.51407`)
     - `F1_camel_d1_10` (`camel_d1`, `tc_frac=0.10`, `tc_rr=1`): `3.45723` (**`-0.01924`**, `2/2` win)
     - `F3_win_scope` (`win_scope_tag=1`, `5.24 ms` per 32K window): `3.44491` (**`-0.03156`**, `2/2` win)
     - **`S_winners` (`F1 + F3`)**: **`3.40918`** (**`-0.06729`**, `s1337=-0.07128`, `s2027=-0.06329`, `2/2` super-additive win; `bpb_all` `-0.0452`)
     - Rejected (0/2 or 1/2): `camel_d3` (`+0.00653`), `sharp_w` (`+0.00070`), `dead_ctx_w` (`-0.00268`).
3. **Eval-Isomorphic `[bos_id]` Prepend on Shifted Windows** (`train.py`, `extra_stream.py`): aligns `StageLoader`, `ExtraWindowStream`, `_eval_static_val_bpb`, and `_fit_and_fold_val_temp` with `nanotb/bpb.py:76`.
4. **Dynamic Singleton-Preserving Holdout Cap** (`train.py`): preserves >=75% of rare `rc==1` repos in training and avoids `rc==2` leakage into `val_doc_ids`.
5. **Zero-Hardcoding `UST-v2` + JSD + Anti-Loop + Task Dedup + Fused Retok/PyArrow `pc.take` Pretag**.
6. **Full Preflight Passed**: `11/11` SHA256 parity, 2-rank Gloo DDP 4-step end-to-end with live subprocess `ExtraWindowStream`, isolated `python3 -I` + `spec_from_file_location` + `torch.inference_mode()`, `nanotb.score --stateless` (`offsets=true`, `roundtrip=true`, `causal=true (0.0)`, `stateless=true (0.0)`), `judge.check_submission == None`.
