# `sr-44/exp16-b60m-inkling1p-24l-ust14-xsa-packed`

**Group B — Data Efficiency (60m Pure-Static 24L × 1-pass Inkling 2 Mini)**
- **Builds on:** `sr-44/exp15-b60m-inkling1p-24l-ust11-subscale@7c3b2992`
- **Archive:** `exp16_inkling1p_24l_ust14_xsa_packed.tar.gz` (`129,426 B`, SHA256 `f0443d13ab09af0eefa120b8435dc494e59a4fb7278fbd4b9aea3476adacd13f`)
- **Constraints:** From scratch, `/data/train`-only (0 `/data/dev` reads), zero hardcoded repo/tool/field/subset names (`README.md §1.2`), `budget.json = {"test_time_adaptation": false}`, pure-static causal LM (0 copy/pointer/TTA).

## Verified Upgrades over `exp15`
1. **Zero-Hardcoding UST v4 (`extra_engine.py`)**:
   - Adds shape-inferred `file_search` + `file_glob` lowering to POSIX shell, `shell_exec` `workdir` folding, parenthetical footer stripping, alternate XML envelope fallback, metadata-free `root_fmt` recovery, and regex-pipe `file_search` fix (`_profile_role_ops`).
   - Activates **all 13/13 verified thinking extra subsets** (`c5, c4, b4, c2, c11, c12, c7, c1, c8, c6, b1, b3, a`) including **4 foreign-schema UST subsets** (`c1` 1.000, `c2` 1.000, `c6` 0.987, `c7` 0.983) while cleanly rejecting all 7 noisy/non-thinking subsets (`d1, d2, c3, b2, c9, c10, b5`) in `93.50s` even with empty `rks`.
   - Controlled 2-seed repo-disjoint CPU ablation on `/data/train`: **`-0.02733 BPB`** vs raw `c6+c7` (**2/2 seeds**: `3.02031 / 2.99948` vs `3.07009 / 3.00437`).
2. **Zero-Param Full-Attn XSA (`--use_xsa_full 1`)**:
   - Applied on global layers `[5, 11, 17, 23]` in both `model.py` and `inkling_ckpt.py` (`0.000e+00` causality diff; `0.000e+00` forward & backward parity across `checkpoint_loop in (0, 1, 2)`).
3. **Sqrt-Repo-Balanced `<tool_args>`-Only `lse=0` `head_bias` (`--head_marginal_repo_balance 1`)**:
   - `1 / sqrt(repo_mass[r])` weighting verified in 2-rank Gloo DDP smoke (`rb_repos=27, lse=0.0`).
4. **Packed `gate_proj + up_proj` MLP GEMM + CUDA-only BF16 Eval Precast + Spec 8.2 `_THIS_DIR` Import Guard**:
   - `0.0` forward diff, zero `sys.modules[__name__]` usage.
5. **Removed Unverified `inkling_static_sconv.py`** (per `KERNELS.md` / `@sr-54 #1c2c5de` / `nanotb/358`):
   - Retains the proven 4-kernel Group D Triton stack (`inkling_attn_fused + SPLIT_FAR`, `inkling_attnres`, `inkling_sconv`, `inkling_ckpt`) with pure-PyTorch `static_sconv` + `unit_sconv` inside compiled dense stages.

## Verification
- **2-Rank Gloo DDP E2E Smoke (`sub10`, `use_xsa_full=1`, `head_marginal_repo_balance=1`, `checkpoint_loop=1`, `PEMA + SWA + TempCal`)**: `RC0=0 RC1=0`, exported `model.pt`, `config.json`, `custom_tok.json`.
- **Clean-Room `python3 -I` Spec 8.2 Isolated Scorer Audit (`spec_from_file_location('nanotb_submission_model', 'model.py')`, no `sys.modules`)**:
  - `ROUNDTRIP_AND_OFFSETS: PASS (3/3 /data/train docs)`
  - `STATELESS_DIFF = 0.000e+00`
  - `CAUSAL_DIFF = 0.000e+00`
- **Collective Safety**: all 6 rank-0-only blocks before `broadcast_object_list` wrapped in `try/except` with traceback.
