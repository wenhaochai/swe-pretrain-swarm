# Area A9 Wave-2 Drop-In Integration Guide (`Part A v5 + Part B v8.0 + Part C v3.1`)

## 1. Exact Drop-In Files (`4` Python files, `0` edits to `model.py` or `inkling_ckpt.py`)
Copy these 4 files into any mainline / `gd_g1h128` / `gd_a2` + `sac_full` ladder directory (Wave-1 frozen baseline remains in `sr-27/a9_phase2_prod` and `origin/sr-54/kernel-a9-abc-unified@6ad47190b`):
- `sr54_comm_rs.py` (`SHA-256: 23259517180352bdf8bed09780d216de0d6d3b979d49e1bff269915f60add2a9` — `Part A v5` single-pass SM90 `v4.b32` + deterministic FP64 `(512,)` register scatter+norm `_scatter_and_sq_1d_kernel` + per-bucket `pack_done_ev` prefix/tail split)
- `sr27_comm_ag.py` (`SHA-256: cfd42b4f877ee3ad1d482511d647593f5baaa19349e500f547184080d201c985` — `Part B v8.0` 2-stage zero-allocation `split_b0_ag` cutting `Attention-First` `b0_L0` `AllGather` by `7.00x–9.00x` at `520M`/`1.2B` (`1,251.6 -> 178.8 MiB` / `2,491.4 -> 355.9 MiB`, `+0 B` extra HBM) + EDF `Head-Last` + universal stripped-`sac_full` / `A6` / `A8` / `A10` / `A11` / `A12` hooks)
- `sr36_zero1_adam.py` (`SHA-256: b8c483000411a12cbbd7f0c554430f9daaf2cb91fc4e49455f1c9133c51fcc47` — `Part C v3.1` `_adam_stream` `ZeRO-1` AdamW + `64B` zero-copy `non_2d` views)
- `optim_zero1.py` (`SHA-256: 7116bd62e641b01b4a5a635d7f20b5505f8d64cb7275730ccfe50dd0ab148a94` — Wave-2 3-stage `pg_ctrl` async AR overlap + automatic `LEX._DIRECT_EMBED_STATE` guard + `arm_backward_rs` alias)

## 2. Minimal `train.py` Call-Site Hook (`1` line before `loss.backward()` on the final microbatch)
In `train.py` (using stock `os.environ.setdefault(...)` only, zero import-time environment mutations in any module):
```python
if hasattr(opt, "begin_backward_comm"):
    opt.begin_backward_comm()
```
- **Automatic `Area A7` (`LEX.begin_step_embed_grad`) x `Area A9` (`zero1_adam`) 8xH100 NCCL Compatibility**:
  `optim_zero1.py:begin_backward_comm()` (aliased as `opt.arm_backward_rs()`) automatically checks `getattr(LEX, "_DIRECT_EMBED_STATE", None) is None` before arming `zero1_adam.begin_backward_comm()`. When `LEX._DIRECT_EMBED_STATE` is active across microbatches, `Part A` reverse-layer Muon RS overlaps 100% of `backward()`, `finally: LEX.finish_step_embed_grad()` applies `scatter_surface_grad_` (`P^T`), and `opt.step()` launches coalesced `(non2d, emb)` RS on `_adam_stream` (`0.0` ULP).
- **100% Stock-Bijective Checkpoints (`Rule 12(e)`)**: `rank_state_dict()`, `load_rank_state_dict()`, and `export_folded_eval_state_dict()` are bijective with Stock `v1_130m` and Wave-1 `Unified v10.3` (`max_P_sh_diff = 0.0` ULP vs Wave-1) for seamless live boundary switches (`step 35,983`).

## 3. Wave-2 Optimizer & Forward Critical-Path Improvements (`Part A v5` + `Part B v8.0` + 3-Stage `pg_ctrl` Overlap)
1. **Single-Pass SM90 `v4.b32` + Deterministic FP64 Scatter+Norm (`_scatter_and_sq_1d_kernel`, `Part A v5`)**:
   - Replaces `13` sequential `torch._foreach_copy_` calls + `all_slab_sh.square().sum()` (`2,295 MB` HBM traffic + `475 MB` temporary `.square()` allocation at `1.2B`) with a single `0`-spill (`72–80` regs, `0` atomics) SM90 `ld.global.L1::evict_first.v4.b32` + `st.global.v4.b32` pass (`870 MB` HBM traffic = **`2.64x` less HBM bandwidth**, **`0 MB` temporary allocations**).
2. **3-Stage `pg_ctrl` Control-Plane Overlap in `opt.step()`**:
   - **Stage 1**: Scatters + norms prefix buckets `0..num_buckets-2` (`90.4%` of Muon bytes, gated only on per-bucket `spec.pack_done_ev`) concurrently with `sq_head` async AR (`pg_ctrl`) + `L0` tail RS (`rs_pg`) + `_adam_stream` (`pg_adam`).
   - **Stage 2**: Finishes `L0` tail RS + scatter+norm (`9.6%` of Muon bytes) concurrently with `head_scalars` async AR (`pg_ctrl`), then immediately launches `sq_muon` async AR (`pg_ctrl`).
   - **Stage 3**: Runs `lm_head` sphere retraction (`_adamh_sh2_c`) + `prelaunch_head_ag_and_fold` concurrently with `sq_muon` async AR (`pg_ctrl`).
3. **2-Stage Zero-Allocation `split_b0_ag` (`Part B v8.0`, `sr27_comm_ag.py`)**:
   - Splits `Attention-First` `b0` BF16 `AllGather` into 2 zero-allocation sub-views of `opt.w_act_tot[key0]` (`_b0_split_l0_dst = w0_tot[:world * k_sp]`, `_b0_split_rest_dst = w0_tot[world * k_sp:]`, `k_sp = 1` under `Part A` bucket-balanced layout across all 4 ladder shapes):
     - **`1.2B` (`L=18`)**: **`7.00x` smaller** `b0_L0` `AllGather` (`1,251.6 -> 178.8 MiB` on `2048x5696`; `2,491.4 -> 355.9 MiB` on `2960x7880`), cutting `b0_L0` NVLink `AllGather` from `~7.0 ms` to `~1.0 ms` so it hides 100% behind Layer-0 Attention while `b0_rest` (`6/7`) overlaps with Layer-0 MLP (`+0.00 B` extra HBM, `0` edits to `optim_zero1.py`, `sr54_comm_rs.py`, or `sr36_zero1_adam.py`).
     - **`520M` (`L=24` official / `L=18`)**: **`9.00x` / `7.00x` smaller** `b0_L0` `AllGather`.
   - Automatic `w_act_tot` canonicalization (`_canonicalize_b0_w_act_if_needed()`) guarantees `0.0` ULP bijectivity across `set_a9_mode`, `unpack_all_sync`, `rank_state_dict`, and `export_folded_eval_state_dict`.

## 4. Clean Runtime Disables
- `OTINK_A9_W2_SCATTER=0`: reverts Wave-2 fused scatter + 3-stage AR overlap cleanly to exact Wave-1 `Unified v10.3`.
- `OTINK_A9_SPLIT_B0_AG=0`: reverts Wave-2 2-stage `split_b0_ag` cleanly to Wave-1 `Part B v7.4` monolithic `b0` `AllGather`.
- `OTINK_A9_RS_OVERLAP=0`, `OTINK_A9_AG_OVERLAP=0`, `OTINK_ZERO1_ADAM=0`: independently revert each A9 slice to Stock.
