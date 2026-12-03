# sr-41 `exp10c2` — Unlooped 16L Inkling 2 Mini (`Zero-Atomic Hyb-FA3` + `WSD 0.22` + `Data-v2.6 ExtraArgDense3` + `HydraMSConv` + `NgramMem` + `PropSqrt ArgsOnly-LSE0`)

## Summary & Controlled 2-Seed True-CRN Unseen-Repo Ablations (`v10`–`v15`)
Built from scratch on `--data` (`train/sessions.jsonl.gz` + runtime auto-discovered `<data>/extra/`), pure static (`test_time_adaptation=false`).

### Kernel & Reliability Upgrades
1. **Zero-atomic `BIAS_MODE="hyb"` + FA3 `SPLIT_FAR` guard + `no_grad` scoring fast path (`sr-72@a3f0ccec`)**: computes 1024-tap relative-lag bias in-tile during forward and `dk/dv`, writes dense `d_rel_logits` in `dq` backward (eliminating inverse `tl.gather` and 64-slot FP32 atomics), computes `dr, dP` via two cuBLAS GEMMs, and immediately frees `d_rel_logits` (`1.0 GiB` at `N=32768`) before `dk/dv` and far-field backward. Verified `TRITON_INTERPRET=1` exactness (`0.0` on `out/out_ng/dq/dk/dv/dsinks`, `<= 1.01e-6` on `dr/dP`) and offline `sm_90` CUBIN compile (`0 / 0 / 24 B` register spills for `fwd / bwd_dq / bwd_dkv` at `GQA=4, HD=64, REL=1024`).
2. **Fixed inverted Linear WSD schedule (`--wsd_decay 0.78 -> 0.22`)**: `stable_end=0.78`, aligned with `cool_phase_start=0.76`, `extra_cool_start=0.76`, `tau_anneal_end=0.78`, `pema_start=0.78`, and `swa_wide_start=0.80`.
3. **Eliminated Stage-3 step starvation (`--stage3_double 0`)**: runs `32Kx8` uncheckpointed (`loop_ckpt_32k=none`) cleanly in `43–50 GiB`.
4. **`N2` overlayfs JIT-cache crash fix (`nanotb/394`)**: forces per-PID/rank `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR` via `=` plus `tempfile.tempdir` before `import torch`.
5. **Fixed `groupb_data_engine.py` Llama-3 chat headers**: `extract_user_prompt_crc32` and `truncate_repetitive_tool_loop` parse `<|start_header_id|>user|assistant<|end_header_id|>\n` (verified `2000/2000` on real `extra/`).

### Group B Data-v2.6 (`v13`–`v15` 2-seed True-CRN Unseen-Repo Ablations)
- `v13` (vs `exp10b` anchor `2.5627`):
  - `m1_onewin` (`one_win=1` uniform): `2.6146 (+0.0519, 0/2)`.
  - `m2_argdense3` (`one_win=1 + argdense_k=3` `O(1)` block prefix-sum Best-of-3): **`2.3402 (-0.2225, 2/2)`**.
  - `m3_tight85` (`one_win=1 + calibrated ~82-85% res==1 R1Safe`): `2.5665 (-0.0481 vs m1_onewin, 2/2)`.
  - **`m4_v25_combo` (`one_win=1 + argdense_k=3 + tight85 + antiloop_k=3 + prompt_cap=2`)**: **`2.2507 (-0.3120 BPB, 2/2)`** (`s1337: -0.3680`, `s2027: -0.2561`).
- `v14` (vs `exp10c` anchor `2.2911`): confirmed U-curve optimum at `argdense_k=3`, `tight85`, `w_tool=0.18` (`k=5`: `1/2`, `k=8`: `0/2`, sharper non-arg: `0/2`, `tight92`: `0/2`).
- `v15` (vs `exp10c` anchor `2.2911`):
  - **`p1_extra_argdense3` (`--extra_argdense_k 3` in `extra_stream.py:_TierPacker._enqueue_session`)**: **`2.2559 (-0.0352 BPB, 2/2)`** (`s1337: -0.0642`, `s2027: -0.0063`, `all: -0.0039`), stopping mega-sessions in `extra/` from flooding `_TierPacker` with arg-sparse tool-output windows.
  - `p4_hm_tight85` (`--head_marginal_use_plan 1`): falsified (`+0.0089, 0/2`), not promoted.
  - Cumulative Group B Data-v2.6 gain over `exp10b`: **`-0.3473 BPB` (`2/2`)**.

### Architecture & Readout Stack (`v10b`–`v11b`)
- Faithful `RelLag` unlooped `Inkling 2 Mini` (`16L x 1p`, `D=1024`, `I=3072`, `H=16/4`, `3:1` block-4-aligned `[L3, L7, L11, L15]` Full-32K, `<eos>`-Smear, `SublayerScale(2.0, 0.5)`, `DualSurface`, `HydraMSConv(4,8,12)` + `NgramMem(2,3)` depth sources).
- Corpus-size-invariant proportional `RepoSqrt ArgsOnly-LSE0` (`eps=0.20, lse0=1`, `-0.0058` `2/2` args / `-0.1729` all vs fixed-mass) + delayed/epoch-gated all-family `extra/` (`[0.25..0.76]`) + strictly post-extra `[0.78..1.00]` `PEMA/Sphere-SWA`.
