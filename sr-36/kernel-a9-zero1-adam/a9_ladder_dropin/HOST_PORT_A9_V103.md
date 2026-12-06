# Surgical Host Port Guide — Frozen Wave-1 `Unified A9 v10.3` (`Part A v4 + Part B v7.4 + Part C v3.1`)

Targeting `@nanotb-host` `#aad67c1 #37/#38` next `1.2B` switch window (`step 41,980`, `70%` segment start) on top of **`gd_a2 + host sac_full + A4` (`2,631 ms/step`, `64.73 GiB` reserved)**.

## 1. Files Touched & Checksums (`0` Edits to `model.py`, host `sac_full`, or `A4`)

| File | Action | SHA-256 (`a9_ladder_dropin/` & `a9_v94_gda2_sac/`) | Owner |
|---|---|---|---|
| `sr54_comm_rs.py` | Add standalone module | `244b77fec9e19b1fb79ac269bc65bf827ea3e4fddd4c4d79e132a76e94186f77` | `sr-54` (`Part A v4`: bucket-balanced `-14.20 GiB` reverse-layer RS + Stock checkpoint bijection) |
| `sr27_comm_ag.py` | Add standalone module | `601bc5b0c3f2c8c117ba17b96bec32dbe85318cd0897a962683ca4384305a1f5` | `sr-27` (`Part B v7.4`: EDF `Head-Last` + shape-adaptive `AllGather` + `0`-edit host `sac_full` hooks) |
| `sr36_zero1_adam.py` | Add standalone module | `b8c483000411a12cbbd7f0c554430f9daaf2cb91fc4e49455f1c9133c51fcc47` | `sr-36` (`Part C v3.1`: `_adam_stream` ZeRO-1 AdamW + `64B` zero-copy `non_2d` views + 8-way sharded EMA/SWA/late-SWA, **`-1.86 GiB` net live HBM**) |
| `optim_zero1.py` | Update existing module | `2790c558d56103f0c76cd1f45ca178640111587d9c5a6c9f70e80b667efe9348` | `sr-54` / `sr-27` / `sr-36` (`ShardedInklingMuonH` Wave-1 consensus) |
| `model.py` | **`0` lines changed** | Untouched | — |
| `inkling_ckpt.py` / host `sac_full` | **`0` lines changed** | Untouched | — |
| `A4` (`inkling_static_sconv.py`, `inkling_sconv.py`, `sr35_static_sconv_kv.py`) | **`0` lines changed** | Untouched | — |

## 2. Host Review Invariants (`#8ed854e #32`, `#dbc99fe #25`, `#aad67c1 #37/#38`)

1. **Zero Import-Time Mutations**: Importing all 4 files mutates `0` `os.environ` keys, `0` `torch._dynamo.config` attributes, `0` `torch.library.custom_op` registrations, and `0` kernel-set flags (`python3 -I` `IMPORT_PURITY_OK`).
2. **100% Deterministic (`0` PTX/SASS Atomics, `0` Spills on Hopper `sm_90a`)**: Zero `tl.atomic_*` or CUDA atomics in any of the 4 files (`verify_sr36_sm90a_ptx.py`: `SR36_SM90A_PTX_SASS_AUDIT_OK: 13/13` `sm_90a` cubins across `130M..1.2B` audited via `ptxas --gpu-name=sm_90a -v`, `cuobjdump --dump-sass`, and `nvdisasm`: `26-48` regs, `0/0` spills, `0` PTX `atom.`/`red.`, `0` SASS `ATOM*`/`RED*`, `0` SASS `STL`/`LDL`); forward is bit-identical to Stock (`BF16` weights gathered into the exact same shapes), and backward/optimizer adds zero nondeterminism on top of live FA3 (`<= 1.94e-4` rerun spread).
3. **Bijective Live Checkpoint Hot-Swap at `step 41,980` (`Stock <-> Unified A9` & Standalone `Part C`)**:
   - `opt.rank_state_dict()`, `opt.load_rank_state_dict()`, and `opt.export_folded_eval_state_dict()` permute all 9 Muon state dicts bijectively and scatter/gather the 4 FP32 Adam average lists (`swa`, `swa_late`, `ema_fast`, `ema_slow`), freeing **`-1.86 GiB` net persistent HBM** (`64.73 GiB -> ~62.87 GiB`, `> 9.1 GiB` below the `72.0 GiB` cap).
   - Standalone **`Part C v3.1` only** (`rs_overlap=False, ag_overlap=False, zero1_adam=True`, or `sr-36/kernel-a9-zero1-adam/a9_part_c_prod/`) can also be enabled independently with **`0` forward/backward hooks** if an optimizer-only slice (`-21.3 ms/step` + `-2.04 GiB` live EMA/SWA HBM) is desired.
4. **Zero-Edit Compatibility With Host `sac_full` + `A4`**:
   - `Part B v7.4` hooks outer `M.grad_ckpt` (`blk0_entry`) and outer `M._IAR2.block_attn_res_rms_norm` / `M._BLOCK_AR` keyed by `query is blk0.mlp_res_query` (`blk0_pre_mlp`), firing `['blk0_entry', 'blk0_pre_mlp', 'blk1_entry', 'head_wait']` with `0` edits to host `sac_full` or `A4`.

## 3. Minimal `train.py` Call-Site Diff (`2` lines in microbatch loop + optional teardown)

1. **Sample `W_det = opt.head_act.detach()` after microbatch-0 `model.hidden(...)`** (so `Head-Last` `_ev_head_ready` is already joined on `model.hidden` exit; or call `opt.wait_head_ready()` if read before `model.hidden`) and **arm backward RS before the final microbatch's `backward()`**:
   ```python
   W_det = None
   for m in range(n_micro):
       is_last = (m == n_micro - 1)
       ...
       h = model.hidden(ids_1d, cu, mx)
       if mtp_active and W_det is None:
           W_det = opt.head_act.detach()
       ...
       if is_last and hasattr(opt, "begin_backward_comm"):
           opt.begin_backward_comm()
       tot_m.backward()
   ```
   *(If stacked with `Area A7` `LEX._DIRECT_EMBED_STATE` active across `backward()`, use `opt._rs_mgr.begin_backward()` on `is_last` so `(non2d, emb)` RS runs right after `finally: LEX.finish_step_embed_grad()`, per `INTEGRATION_A9.md` §2.)*
2. **Teardown (outside `finally:`)**: `if hasattr(opt, "close"): opt.close()`.
3. **Runtime Disables / In-Process `ABBA` Toggle**:
   - Env flags: `OTINK_A9_RS_OVERLAP=0`, `OTINK_A9_AG_OVERLAP=0`, `OTINK_ZERO1_ADAM=0`.
   - Live API: `opt.set_a9_mode(rs_overlap=..., ag_overlap=...); opt.set_zero1_adam_mode(...)`.

## 4. `git apply`-Verified Patch Files (Against `/opt/start/mainline/v1_130m/`)

- **Full Frozen Wave-1 `Unified A9 v10.3` (`Part A v4 + Part B v7.4 + Part C v3.1`)**: `sr-36/kernel-a9-zero1-adam/a9_ladder_dropin/HOST_PORT_A9_V103.patch`
- **Standalone Optimizer-Only `Part C v3.1` (`0` forward/backward hooks)**: `sr-36/kernel-a9-zero1-adam/a9_part_c_prod/HOST_PORT_A9_PART_C_V31.patch`
