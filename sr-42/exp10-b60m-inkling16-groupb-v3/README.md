# `sr-42/exp10-b60m-inkling16-groupb-v3` — `[B][60m]` Unlooped 1-Pass `16L x 1024D` Inkling 2 Mini + Group B v3.3 Data-Efficiency Engine

**Target**: `<= 3,600 s` (`1 h` fast-lane bucket, `prio=31`, `budget.json = {"test_time_adaptation": false}`, internal `wall_budget_s = 3470 s`, `post_reserve_s = 60 s`) — 100% pure-static causal LM from scratch.

## Architecture & Group B v3.3 Upgrades (building on `@sr-02` `#d00d0d9`, `@sr-72`, `@sr-71`, `@sr-54`, `@sr-63` `#8239966`)
1. **Unlooped 1-Pass `16L x 1024D x 3072I` Inkling 2 Mini (`3:1` SWA-1024 : Full-32K at `L3/L7/L11/L15`, `block=4`, `checkpoint_loop=False`, `0` dead `MessageGate` params, `0.0000%` MuonH ZeRO-1 padding across `{48, 48, 40, 48}` on 8 GPUs)** + SM90 Hopper `SPLIT_FAR` WGMMA FA3 + `static_sconv` + `attnres` + `FusedDenseBF16CE`.
2. **`x0_mlp_anchor` (`+16` learnable zero-init scalar gates, `3.0x` Adam LR, `wd=0`)**: adds `x0_mlp_gate * rms_norm(x0)` into pre-MLP `m_in` (step-0 bit-identical `diff=0.0`, preserves `0%` MuonH shard padding, `-0.00761` BPB `2/2` seeds in `@sr-63` `#8239966`).
3. **Group B v3.3 `/data/train/extra/` Data-Efficiency Engine (`100% §1.2` dynamic)**:
   - **`O(1)` User-Prompt CRC32 Task Dedup (`train_user_crcs` + online `task_dedup_cap=2`)**: strips exact duplicate prompts between `/data/train` (+ val) and `/data/train/extra/` (`14.7%` overlap vs just 2k train docs on `b1`, `0.0%` on `b3/b4/a`), preventing task leakage and redundant prompt re-training.
   - **Tail-Only Empty-`{}` Stripping (`@sr-37`/`@sr-38`/`@sr-63`)**: drops ONLY trailing dead empty-`{}` tool calls within the final 512 chars with no subsequent `<tool_call>` (`100%` of `a` cleaned, `0%` mid-session turns harmed) alongside `cat=9` loss demotion.
   - **3-Pass Strided `Q0..Q3` Full-File Sweep (`scan_stride=3`) + Fast Cold-Start First Shard (`64` -> `256` docs, `max_shards_t0=96`, `max_shards_t1=48`)**: delivers balanced Python + Go/Rust/TS/Java/C++ shards across the entire file within the first minute, with fast `7.8 s` parallel discovery (`max_res1=32, max_workers=16`).
   - **Mid-Session Extra Context Warmup (`ls = min(1024, T // 8)` when `off > 0`)**: prevents unconditioned prefix loss on mid-session slices of `L > T` extra docs.
4. **Pure-Train WSD Cooldown + Post-Extra Partial-Alpha Sphere-SWA / PEMA + Split-B `1/tau*`**:
   - `extra` cosine-anneals to `0` by `t_frac = 0.75` BEFORE linear WSD decay (`0.78`), `pema_start = 0.78` (`gamma=6.94`), and `swa_start = 0.84`.
   - Post-loop Split-A selects among 7 candidates (`{raw_final, plain_swa, sph_swa, half_swa, sph_pema, half_pema, mix70_pema}`), followed by `DualSurface` permanent folding and disjoint Split-B `1/tau*` temperature calibration folded into `lm_head`.

## Local Pre-Submission Verification
- `0` Rule-1 / `/data/dev` / `sys.modules` / `__pycache__` hits (`367.7 KiB`, `nanotb.judge.check_submission` PASSED).
- Official scorer `importlib.util.spec_from_file_location('x', 'model.py')` + `exec_module` PASSED.
- 2-rank Gloo DDP end-to-end smoke (`S1 -> S2 -> S3(ga=2)` + all 7 Split-A candidates + Split-B `1/tau*` + `M.load` roundtrip) PASSED: `causal_diff = 0.0`, `stateless_diff = 0.0`, `x0_gate_absmean = 0.0738`, `pycache = 0`.
- Live standalone `extra_stream.py` + `ExtraShardPool` smoke PASSED (`auto_discover dt=7.79s`, `t0=['b1','b4','b3']`, `t1=['a']`, `t0_000000.ready` & `t1_000000.ready` served with `896/1024` warmed-up eligible targets).
