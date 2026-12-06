# Host Port Guide — Area `A8` for Live `1.2B` `step 41,980` (`#aad67c1 #37/#38`)

## 1. Frozen Kernel Files & Determinism / Import Audit
- **`sr26_optim_elem.py` (`Part C_v4`, `@sr-26`)**:
  - `sha256`: `5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126`
  - **Import side effects**: `0` (`0` env/Dynamo/global mutations, `0` `torch.library` / `custom_op` registrations)
  - **Atomics**: **`0` `tl.atomic_*` instructions** anywhere in the file (two-stage tile-to-partials FP64/FP32 reductions)
  - **Runtime selectors**: **`0`** (static `64x64` / `IS_VEC: tl.constexpr` dispatch)
- **`sr52_muon_ns.py` (`Part B_v4`, `@sr-52`)**:
  - `sha256`: `c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49`
  - **Import side effects**: `0` (`ENABLED = False` at import; `0` `custom_op` registrations)
  - **Runtime selectors**: **`0` required** (`_pick_ns_impl` uses static deterministic defaults `persistent_small16` / `hybrid_q64` / `syrk_128_s3` / `syrk_64_s3` when `NS_IMPL` is empty — do not call `select_ns_impl`)
- **`a8_bwd_overlap.py` (`Part A`, `@sr-50`)**:
  - `sha256`: `3275bee2574bbc7c04a927b29b85bc81b4f10c17fb619f4b061bb8df1f83bcb1`
  - **Import side effects**: `0` (`0` `custom_op` registrations; **0** `tl.atomic_*` ops)

---

## 2. Touched-File Footprint by Option

### Option 1 — `Part C_v4` Only (`c_v4`, `0` Atomics, `0-Line Diff` to `optim_zero1.py` / `model.py` / `sac_full`)
- Add `sr26_optim_elem.py`.
- **`0` lines changed** in `optim_zero1.py`, `model.py`, `sac_full`, `data_prep.py`, `lexical.py`, `cuda_kernels.py`.
- In `train.py` (`main()`, before `OZ.compile_optim_helpers()` / constructing `OZ.ShardedInklingMuonH`):
```python
import sr26_optim_elem as SR26
SR26.install_into_optim_zero1(OZ)
```
- Optional MTP AdamW fusion (`1` launch instead of PyTorch `AdamW` + `norm()`):
```python
if getattr(opt, "_sr26_active", False):
    mtp_opt._sr26_mtp_engine = SR26.make_mtp_adam_engine(mtp_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0)
# At MTP step site:
mtp_eng = getattr(mtp_opt, "_sr26_mtp_engine", None)
if mtp_eng is not None and mtp_eng.use_triton:
    pg0 = mtp_opt.param_groups[0]
    b1_m, b2_m = pg0.get("betas", (0.9, 0.98))
    mtp_eng.step_and_clip(
        lr_0=mtp_lr, wd_0=float(pg0.get("weight_decay", 0.01)),
        lr_1=mtp_lr, wd_1=float(pg0.get("weight_decay", 0.01)),
        b1=float(b1_m), b2=float(b2_m), eps=float(pg0.get("eps", 1e-8)),
        adam_opt=mtp_opt,
    )
```

### Option 2 — `Part B_v4 + Part C_v4` (`bc_v4`, `0-Line Diff` to `optim_zero1.py` / `model.py` / `sac_full`, `+0.00 GiB` Extra NCCL PGs)
- Add `sr52_muon_ns.py` and `sr26_optim_elem.py`.
- **`0` lines changed** in `optim_zero1.py`, `model.py`, `sac_full`, `data_prep.py`, `lexical.py`, `cuda_kernels.py`.
- In `train.py` (`main()`, before `OZ.compile_optim_helpers()` / `OZ.ShardedInklingMuonH`):
```python
import sr52_muon_ns as SR52
import sr26_optim_elem as SR26
SR52.install_into_optim_zero1(OZ, enabled=True)  # uses static _pick_ns_impl (0 select_ns_impl calls needed)
SR26.install_into_optim_zero1(OZ)
```
- Also compatible out-of-the-box (`0` extra edits) with Area `A9` Wave-1 (`6ad47190b`) and Wave-2 (`8e5ceaa69` / `57fb8769b` `Part A v5 w2_fused_scatter + Part B v8.1 sac_v2_host + Part C v3.1`).

### Option 3 — Unified `Part A + Part B_v4 + Part C_v4` (`abc_v4`, Backward-to-Optimizer Overlap, `-0.45 GiB` Persistent Grad Buffers)
- Add `a8_bwd_overlap.py`, `sr52_muon_ns.py`, and `sr26_optim_elem.py`.
- **`0` lines changed** in `model.py`, `sac_full`, `data_prep.py`, `lexical.py`, `cuda_kernels.py`.
- **`+23 / -0` lines** in `optim_zero1.py`:
```diff
--- a/optim_zero1.py
+++ b/optim_zero1.py
@@ -391,6 +391,8 @@
         )
         self._init_adam()
         self.clear_avgs()
+        import a8_bwd_overlap as A8O
+        self._a8_overlap = A8O.A8BackwardOverlapEngine(self, model)
 
     def _init_adam(self):
         opt_cls = torch.optim.AdamW if self.emb_wd > 0.0 else torch.optim.Adam
@@ -485,6 +487,8 @@
         self.cum_b2_muon = 1.0
         self._init_adam()
         self.clear_avgs()
+        if getattr(self, "_a8_overlap", None) is not None:
+            self._a8_overlap.reset_state()
 
     @torch.no_grad()
     def clear_avgs(self):
@@ -746,6 +750,12 @@
         return row_nu
 
     @torch.no_grad()
+    def begin_backward_overlap(self, **kwargs) -> bool:
+        if getattr(self, "_a8_overlap", None) is None:
+            return False
+        return self._a8_overlap.begin_backward_overlap(**kwargs)
+
+    @torch.no_grad()
     def step(
         self,
         lr: float,
@@ -756,6 +766,19 @@
         batch_mult: float = 1.0,
         fball_radius_scale: float = 1.0,
     ):
+        if getattr(self, "_a8_overlap", None) is not None and self._a8_overlap.enabled:
+            if self._a8_overlap._armed:
+                return self._a8_overlap.finish_step()
+            return self._a8_overlap.step_from_post_backward(
+                lr,
+                adam_lr,
+                gW_full_or_pad,
+                head_works_list,
+                mom_cd_frac=mom_cd_frac,
+                batch_mult=batch_mult,
+                fball_radius_scale=fball_radius_scale,
+            )
+
         self.t += 1
         self._final_adam_backup = None
         stats = {}
```
- In `train.py`:
  1. Call `SR52.install_into_optim_zero1(OZ, enabled=True)`, `SR26.install_into_optim_zero1(OZ)`, and `SR26.install_into_a8_overlap(A8O)` before `OZ.compile_optim_helpers()` / `OZ.ShardedInklingMuonH(...)`.
  2. Bind MTP flat grad buffer once: `if getattr(opt, "_a8_overlap", None) is not None and opt._a8_overlap.enabled: opt._a8_overlap.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)`.
  3. On `if is_last:` right before `tot_m.backward()`, call `a8_overlapped = opt.begin_backward_overlap(...)` and skip manual post-backward MTP `all_reduce` / `mtp_opt.step()` when `a8_overlapped` is `True`.
  4. Before `dist.destroy_process_group()` (outside any `finally:` block per Rule 5), call `opt._a8_overlap.destroy_comm_groups()`.

---

## 3. Verification Artifacts on `origin/sr-26/kernel-a8-live-12b-abba`
- **`HOST_PORT_A8_ABC_V4.patch`**: `git apply --check` / `git apply` verified `+23 / -0` patch against `/opt/start/mainline/v1_130m/optim_zero1.py`.
- **`verify_a8_sm90a_ptx.py`**: Compiles all `52` Hopper `sm_90a` specializations (`sr26=34`, `sr52=16`, pinned `inkling_sconv` `"scan_r32_u1_w1"` `ATOMIC_DSW=0 = 2`) via `triton.compile(ASTSource(...), target=GPUTarget("cuda", 90, 64))` and `ptxas --gpu-name=sm_90a -v`: **`0` non-FP64 `atom.`/`red.` instructions anywhere, `0` atomics of any kind in `sr26 + sconv`, and `0/0` register spills across all `52/52` kernels**.
- **Wave-2 `A9 v8.1 @ 57fb8769b` / `f90e133be` x `Frozen A8 B_v4 + C_v4`** (`4`-rank DDP + `TRITON_INTERPRET=1`): `a9_w2_losses == a9_w2_a8_bc_losses` (`0.0` diff across all steps), `loss_diff_a9_a8_vs_stock = 4.76837158203125e-07`, `loss_diff_hotswap_vs_stock = 0.0`, `folded_sd_max_diff_a9_a8 = 2.980232238769531e-07`.
- **Wave-4 `A10 sac_plus` & `sac_plus_keepres` (`origin/sr-59/a10_w4_prod@9979c8c80`) x `Frozen A8` (`c_v4`, `bc_v4`, & `abc_v4`)** (`2`-rank DDP, `n_micro = 2`, `42` BF16 `_W_CACHE` entries refreshed via `_bump_param_versions`): `max_dl_sac_plus_vs_sac_full_bc = 0.0`, `max_dl_sac_plus_abc_vs_sac_full_bc = 0.0`, `max_dl_keepres_abc_vs_sac_full_bc = 0.0`, `max_dp_plus_abc_vs_sac_full_bc = 0.0`, `max_dp_keepres_abc_vs_sac_full_bc = 0.0`.
- **Simultaneous 4-Area `step 41,980` Stack (`A7 Gen-17 v15r3 [a9e30f5d + 71cd943a + 79c4b8b2]` + `Frozen A8 B_v4 & C_v4` + `A9 Wave-2 [23259517 + 8bd91f3b + b8c48300 + 7116bd62]` + `A10 Wave-4 sac_plus & sac_plus_keepres [24406373 + 11e91232]`)** (`2`-rank DDP, `python3 -I`, `TRITON_INTERPRET=1`, `NANOTB_LEX_TRITON_CPU_TEST=1`, `surface_rows` + `head_surface_rows`, `LEX.begin_step_embed_grad(..., n_micro=2)`, `SWA + SWA_late + PEMA`, `rank_state_dict` / `load_rank_state_dict` roundtrip, `export_folded_eval_state_dict(use_ema_slow={False,True})`): `max_dl_sac_plus_vs_sac_full_with_a7_a8_a9 = 0.0`, `max_dl_keepres_vs_sac_plus = 0.0`, `max_dfolded_sac_plus_vs_sac_full_with_a7_a8_a9 = 0.0`, `max_dfolded_ema_sac_plus_vs_sac_full_with_a7_a8_a9 = 0.0`.
- **Option 3 (`A7 Gen-17 v15r3` + `Frozen A8 abc_v4 [3275bee2 + c16b455e + 5786d97d]` + `A10 Wave-4 sac_plus & sac_plus_keepres`)** (`2`-rank DDP, `python3 -I`, `TRITON_INTERPRET=1`, `NANOTB_LEX_TRITON_CPU_TEST=1`, `LEX.begin_step_embed_grad(..., n_micro=2)` + `a8_bwd_overlap._drain_unlaunched_hooks_before_finish`, `SWA/PEMA`, `export_folded_eval_state_dict(use_ema_slow={False,True})`): `max_dl_abc_sac_plus_vs_bc_sac_full = 0.0`, `max_dl_abc_keepres_vs_abc_sac_plus = 0.0`, `max_dfolded_abc_sac_plus_vs_bc_sac_full = 0.0`, `max_dfolded_ema_abc_sac_plus_vs_bc_sac_full = 0.0`.
- **Simultaneous 5-Area `step 41,980` Stack (`A6 v6.5 [edbcd3b3 + d64c666b + 06a60bcc]` + `A7 Gen-17 v15r3` + `Frozen A8 B_v4 & C_v4` + `A9 Wave-2` + `A10 Wave-4 sac_full / sac_plus / sac_plus_keepres`)** (`2`-rank DDP, `python3 -I`, `TRITON_INTERPRET=1`, `NANOTB_LEX_TRITON_CPU_TEST=1`, `model.mark_weights_dirty()`, `SWA/PEMA`, `export_folded_eval_state_dict(use_ema_slow={False,True})`): `max_dl_5area_plus_vs_full = 0.0`, `max_dl_5area_keep_vs_plus = 0.0`, `max_dfolded_5area_plus_vs_full = 0.0`, `max_dfolded_ema_5area_plus_vs_full = 0.0`.
- **`format_a8_live12b_readout.py`**: Deterministic parser/formatter for `A8_LIVE12B_SUMMARY` JSON (`runtime_selectors_called == 0`, `ATOMIC_DSW == 0`, `swa_pema_preallocated_and_active == True`).

