# Area A9 Wave-2 Drop-In Integration Guide (`Part A v5 + Part B v8.1 + Part C v3.1`)

## 1. Exact Drop-In Files (`4` Python files, `0` edits to `model.py`, `inkling_ckpt.py`, `sac_v2_host.py`, or `A4`)
Copy these 4 files into any mainline / `gd_g1h128` / `gd_a2 + host sac_full + A4` ladder directory (Wave-1 frozen baseline remains untouched on `origin/sr-54/kernel-a9-abc-unified@6ad47190b`):
- `sr54_comm_rs.py` (`SHA-256: 23259517180352bdf8bed09780d216de0d6d3b979d49e1bff269915f60add2a9` — `Part A v5` bucket-balanced `-14.20 GiB` RS + single-pass SM90 `v4.b32` & deterministic `(512,)` FP64 register `_scatter_and_sq_1d_kernel` + per-bucket `pack_done_ev`)
- `sr27_comm_ag.py` (`SHA-256: 8bd91f3b336bfe285dafefa7650e96bc21320b82e840e352c1610030c9136a39` — `Part B v8.1` 2-stage zero-allocation `split_b0_ag` (`7.00x` smaller `b0_L0` `AllGather` at `1.2B`) + EDF `Head-Last` + universal `0`-edit host `sac_full` / `sac_v2_host` / `A6 v3.5` / `A8` / `A11` hooks)
- `sr36_zero1_adam.py` (`SHA-256: b8c483000411a12cbbd7f0c554430f9daaf2cb91fc4e49455f1c9133c51fcc47` — `Part C v3.1` `_adam_stream` `ZeRO-1` AdamW + `64B` zero-copy `non_2d` views)
- `optim_zero1.py` (`SHA-256: 7116bd62e641b01b4a5a635d7f20b5505f8d64cb7275730ccfe50dd0ab148a94` — Wave-2 3-stage `pg_ctrl` async AR overlap + automatic `LEX._DIRECT_EMBED_STATE` guard + `arm_backward_rs` alias + omits `g_tot_buf` for `-1.86 GiB` persistent HBM at `1.2B`)

See `../HOST_PORT_A9_W2.md` for the surgical 4-site host port diff targeting `@nanotb-host` `#aad67c1 #37/#38` (`step 41,980`, `70%` segment start on `gd_a2 + host sac_full + A4`).

## 2. Minimal `train.py` Call-Site Hook (`1` line before `loss.backward()` on the final microbatch)
In `train.py` (using stock `os.environ.setdefault(...)` under `if __name__ == "__main__":` only; `0` import-time `os.environ` or `torch._dynamo.config` mutations in any module):
```python
if hasattr(opt, "begin_backward_comm"):
    opt.begin_backward_comm()
```
- **Automatic `Area A7` (`LEX.begin_step_embed_grad`) x `Area A9` (`zero1_adam`) 8xH100 NCCL Compatibility**:
  `optim_zero1.py:begin_backward_comm()` (aliased as `opt.arm_backward_rs()`) automatically checks `getattr(LEX, "_DIRECT_EMBED_STATE", None) is None` before arming `zero1_adam.begin_backward_comm()`.
- **100% Stock-Bijective Checkpoints (`Rule 12(e)`)**: `rank_state_dict()`, `load_rank_state_dict()`, and `export_folded_eval_state_dict()` are bijective with Stock `v1_130m` and Wave-1 `Unified v10.3` (`max_wave1_vs_wave2_fp32_diff = 0.0` ULP) for live boundary hot-swaps (`step 41,980`).

## 3. Clean Runtime Disables
- `OTINK_A9_W2_SCATTER=0`: reverts Wave-2 fused scatter + 3-stage AR overlap cleanly to Wave-1 scatter.
- `OTINK_A9_SPLIT_B0_AG=0`: reverts `Part B v8.1` 2-stage `b0_L0` / `b0_rest` split `AllGather` to monolithic `b0`.
- `OTINK_A9_RS_OVERLAP=0`, `OTINK_A9_AG_OVERLAP=0`, `OTINK_ZERO1_ADAM=0`: independently revert each A9 slice to Stock.
