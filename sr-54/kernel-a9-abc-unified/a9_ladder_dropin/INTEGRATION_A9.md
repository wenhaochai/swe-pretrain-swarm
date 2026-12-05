# Area A9 Drop-In Integration Guide (`Part A v4 + Part B v7.4 + Part C v3.1`)

## 1. Exact Drop-In Files (`4` Python files, `0` edits to `model.py` or `inkling_ckpt.py`)
Copy these 4 files into any mainline / `gd_g1h128` / `gd_a2` + `sac_full` ladder directory:
- `sr54_comm_rs.py` (`SHA-256: 244b77fec9e19b1fb79ac269bc65bf827ea3e4fddd4c4d79e132a76e94186f77` — `Part A v4` bucket-balanced reverse-layer `ReduceScatter`)
- `sr27_comm_ag.py` (`SHA-256: 601bc5b0c3f2c8c117ba17b96bec32dbe85318cd0897a962683ca4384305a1f5` — `Part B v7.4` EDF `Head-Last` + shape-adaptive `AllGather` + universal stripped-`sac_full` / `A6` / `A8` / `A10` / `A11` hooks)
- `sr36_zero1_adam.py` (`SHA-256: b8c483000411a12cbbd7f0c554430f9daaf2cb91fc4e49455f1c9133c51fcc47` — `Part C v3.1` `_adam_stream` `ZeRO-1` AdamW + `64B` zero-copy `non_2d` views)
- `optim_zero1.py` (`SHA-256: 2790c558d56103f0c76cd1f45ca178640111587d9c5a6c9f70e80b667efe9348` — unified `ShardedInklingMuonH` drop-in)

## 2. Minimal `train.py` Call-Site Hook (`1` line before `loss.backward()` on the final microbatch)
In `train.py` (using stock `os.environ.setdefault(...)` only, zero import-time environment mutations in any module):
```python
if hasattr(opt, "begin_backward_comm"):
    opt.begin_backward_comm()
```
Call `opt.begin_backward_comm()` right before the final microbatch's `loss.backward()` (and before `opt.close()` at training exit if desired). All checkpoints (`rank_state_dict()`, `load_rank_state_dict()`, `export_folded_eval_state_dict()`) are **100% bijective with Stock `v1_130m` / live `1.2B` ladder checkpoints** (`cross-layout max diff = 2.38e-7`) for seamless live boundary switches (e.g. `step 35,983`).

## 3. Stripped Host `sac_full` (`#aad67c1`) & Cross-Area Compatibility (`#8ed854e #32`)
- **Zero edits required in `@nanotb-host`'s stripped `sac_full` `inkling_ckpt.py` (`#aad67c1`) or `model.py`**:
  - `Part B v7.4` (`sr27_comm_ag.py`) wraps outer-eager `M.grad_ckpt` (re-checked if `inkling_ckpt.patch(M)` runs either before or after `ShardedInklingMuonH(...)`) and post-wraps outer-eager `M._BLOCK_AR` + `M._IAR2.block_attn_res_rms_norm` on `blk0.mlp_res_query` (plus `sac_mm_linear_swiglu` if present), firing `['blk0_entry', 'blk0_pre_mlp', 'blk1_entry', 'head_wait']` with `0.0` `|dLoss|` and `0` `torch.compile` guard churn.
- **Persistent HBM Delta vs Stock on `1.2B` (`A2 + sac_full = 69.1 GiB`, cap `<= 72.0 GiB`)**:
  - Stock `g_tot_buf` (`3.516 GiB`) + Stock replicated Adam states (`0.757 GiB`) = `4.273 GiB` is replaced by `Part A v4` bucket-balanced RS (`4.076 GiB`, `g_tot_buf` omitted) + `Part C v3.1` sharded `ZeRO-1` Adam (`0.379 GiB`, `adam_flat_buf = None`) + `Part B v7.4` `b2` slab (`0.117 GiB`) = **`+0.30 GiB` net (`~69.4 GiB <= 72.0 GiB` cap)**.
- **Clean Runtime Disables**:
  - `OTINK_A9_RS_OVERLAP=0`, `OTINK_A9_AG_OVERLAP=0`, `OTINK_ZERO1_ADAM=0` independently revert each slice cleanly to Stock.
