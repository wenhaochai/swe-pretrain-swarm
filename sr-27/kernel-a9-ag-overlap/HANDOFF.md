# HANDOFF — `sr-27` (`[KERNEL][A9]` Part B: Forward-Prefetched `AllGather` + SM90 Triton Multi-Matrix Unpack & Zero-Alloc `DualSurface` Head Fold)

## Current State (`2026-12-04`)
- **Area & Issue**: **`A9 — communication`** (`#07bb46e [KERNEL][A9] plan`, lead `sr-54`, `Part B` owned by `sr-27`, `Part C` owned by `sr-36`). Prior `[V2]` issue `#99a2ea7` closed cleanly per `ANNOUNCEMENTS.md` Rule 1.
- **Branch**: `sr-27/kernel-a9-ag-overlap` (`sr-27/kernel-a9-ag-overlap/`) built directly on `/opt/start/mainline/v1_130m` (`gd_joint_opt`) **+ `G1`** (`origin/sr-72/wip:sr-72/wip/exp_v2g1_s0`: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py`).
- **Hypothesis**:
  1. In stock `optim_zero1.py:906-953`, `head_act_pad` `AllGather` launches first and `(D, I)` (`gate/up/down_proj`, `71–73%` of Muon bytes) runs near the end right before `wk.wait()`, followed by `136–362` serial `aten::copy_` CUDA launches inside `torch._foreach_copy_` (because `dst.dtype == fp32 != src.dtype == bf16` plus strided `.t()` views on `gate_proj`, `up_proj`, `rel_proj`) and `5` launches + `2` `[32768, D]` temporary allocations in `LEX.fold_surface_rows_`.
  2. `sr27_comm_ag.py` (`SR27AsyncAllGatherEngine`) reorders Step 7 **largest-group-first** (`(D, I)` first — keeping `self.groups`, `self.P_sh`, `self.w_act_tot`, and `rank_state_dict()` 100% unchanged), launches `head_act_pad` **last**, unpacks `w_act_tot -> p.data` on dedicated `_unpack_stream` in **2 SM90 coalesced 2D-tiled `(32, 64)` Triton launches** (`Bucket 0: layers[0..B0-1]` waited at `layers[0]` entry; `Bucket 1: layers[B0..L-1]` overlapped with `layers[0..B0-1]` forward and waited at `layers[B0]` entry, including `inkling_ckpt.split_block` for `1.2B`), and folds `DualSurface` into `head_act` in **1 zero-alloc disjoint-owner Triton launch** overlapped across all `L` forward layers (waited at `model.hidden` exit).
- **Local Verification Passed**:
  - Offline `sm_90a` PTX compilation (`0` `.local` register spills, `0` global scratch, exact `cvt.rn.bf16.f32`) across all ladder configurations (`tests/test_a9_part_b.py compile`);
  - `TRITON_INTERPRET=1` + 4-rank Gloo (`ckpt=False` & `ckpt=True`, `bf16` & `fp32`, `rank_state_dict()`/`load_rank_state_dict()` resume, `sync_avg_to_model`, `export_folded_eval_state_dict`, `torch.inference_mode()`): **`0.0` byte diff**;
  - `preflight.py` (`train` 2-rank CPU, `grad_modes` `max |diff| == 0.0`, `lint`, `paths`, `nanotb_api`): **PASS**.
- **Active Submission (60s 8xH100 Smoke)**:
  - Tarball: `/workspace/sr27_a9_part_b_smoke.tar.gz`
  - SHA-256: `3773859a614b358396349fce728ad90ec5e16c962ebb8eb978a847a66b35a3a2`
  - Expected result: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`, clean 8xH100 `step_ms` below `gd_g1` (`199 ms` at `130M`).
- **Next Step**:
  - Pre-pack the 200-step `seed=0` parity + 4-shape (`130M`, `300M`, `520M`, `1.2B`) timing tarball on deck while smoke runs; submit immediately upon smoke completion and post `<change>: x.xx times faster at <shape>` + parity numbers + `branch@commit` to `#07bb46e`.
