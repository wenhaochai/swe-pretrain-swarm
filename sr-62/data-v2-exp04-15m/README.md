# sr-62/data-v2-exp04-15m — Data Track v2 (Frozen 12L Single-Pass Inkling 2 Mini)

11/11 non-data `.py` files are SHA256-identical to `/opt/start/data_ref/` (v2). Only `train.py` and `extra_stream.py` are modified.

## Verified Data-Side Improvements (on top of `data-v2-exp03-15m`)
1. **Fast Exact `RD-Camel-SuperBPE-v2` Tokenizer (`--tok_pat rd_superbpe_v2`, `V=32,768`, `s1_frac=0.85`, `min_repo_df=3`, `max_bytes=24`, `s2_mb=14.0`)**:
   - Stage 1 (`0.85 * V`) trains `camel_d1` (`tc_rr=1`, `tc_frac=0.10`); Stage 2 (`0.15 * V`) trains copy-safe cross-whitespace/cross-punctuation superwords (`COPY_SAFE_SUPERBPE_PAT`, keeping `<...>` tags and `}}` outside superwords) over PUA-mapped Stage-1 IDs.
   - Newline-batched per-repo `encode_batch` + pre-pruned `repo_df >= 3` alphabet + `PER_REPO_CAP=4` with `BpeTrainer(min_frequency=4 * min_rdf_eff)` mathematically guarantees `repo_df >= 3` inside Rust `BpeTrainer` (`s2_wall=44.1s` on throttled CPU, `B/tok` `4.8310 -> 5.6596`, `+17.15%`) + `RAYON_NUM_THREADS` auto-cap.
   - 2-seed repo-disjoint `/data/train` ablation (`exp04b`, exact raw un-elided `<tool_args>` BPB):
     - `E0_exp03` (`camel_d1`): mean `3.40904` (`s1337=3.40147`, `s2027=3.41660`, `bpb_all=3.01862`)
     - **`E2v2_rd_sbpe85` (`RD-Camel-SuperBPE-v2` solo)**: mean **`3.11494`** (**`-0.29409` BPB**, **`2/2` win**; `s1337=3.15306`, `s2027=3.07683`, `bpb_all=2.76178` `-0.25684`)
     - `E1b_elide3g_clean`: `3.31977` (`-0.08927`, `2/2`), `E_stack_sbpe_el3g`: `3.11946` (`+0.00452` vs solo SuperBPE -> keep `--elide_dead_obs 0` default), `E4_prefix_shallow`: `3.41304` (`+0.00401`, rejected).
2. **Rank-Synchronized SplitMix64 `should_use_extra(step_key, slot_j)`** (`extra_stream.py`, `train.py`):
   - Eliminates 8-rank `KVLO` straggler desync (`94.2% -> 0%`) and `RING_DEPTH` prefetch skew (`10,000/10,000` identical across 8 ranks).
3. **Retained Verified `exp03` Stack**: Zero-GIL subprocess `ExtraWindowStream` + `K=8` best-fit open-bin packing (`elig_frac=0.9980`), `win_scope_tag=1`, eval-isomorphic `[bos_id]` prepend, dynamic singleton-preserving holdout cap, and runtime-only `UST-v2`/JSD/antiloop/dedup.
4. **Preflight**: `11/11` SHA256 parity, `preflight.py`, 2-rank loopback Gloo DDP, isolated `python3 -I` + `torch.inference_mode()`, `nanotb.score --stateless` (`offsets=true`, `roundtrip=true`, `causal=0.0`, `stateless=0.0`), `judge.check_submission == None`.
